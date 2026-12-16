"""Fast spoken-command handling for the demo chat.

Speed matters more than open-ended understanding here, so a turn is:

1. speech -> text (the browser's own recognizer, or Qwen3-ASR on the server);
2. text -> a fixed command with plain pattern matching (no model call);
3. anything that is not a command -> one short chat reply from a small text model.

Commands run immediately; playback runs in the background so the reply (and
"停") never waits for a motion to finish.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

from .robot import RobotError
from .skills import clean_name

STOP_WORDS = ("停", "别动", "不要动", "急停", "暂停")
RECORD = re.compile(r"(录|学)(一个|一下|个)?(新)?(动作)|看我(做|的)|跟我学|重新录|重录")
REDO = re.compile(r"重录|重新录|再录")
DISCARD = re.compile(r"(不要|删掉|丢掉|算了).*(这个|刚才)|不存了")
SAVE = re.compile(r"(存|保存|记住|存起来|记下来).{0,4}?(叫|叫做|名字是|名字叫|命名为|为)\s*[“\"']?(?P<name>[^”\"'。！!？?，,]+)")
SAVE_NO_NAME = re.compile(r"^(存|保存|记住|存起来|记下来)(吧|一下|起来)?[。！!]?$")
PLAY_DRAFT = re.compile(r"^(播放|放一下|放一遍|再放一遍|回放|试一下|看看|做一下|做一遍|演示一下)(刚才的|刚刚的|这个)?(动作)?[。！!]?$")
LIST = re.compile(r"(会|有)(什么|哪些)(动作)?|动作库|学会了(什么|哪些)")


@dataclass(slots=True)
class Command:
    kind: str  # stop, record, play_draft, save, ask_name, discard, play, list
    name: str = ""


def _strip(text: str) -> str:
    return re.sub(r"\s+", "", text).strip("。！!？?，,.")


def parse(text: str, library: list[str], has_draft: bool) -> Command | None:
    said = _strip(text)
    if not said:
        return None
    if any(word in said for word in STOP_WORDS) and len(said) <= 6:
        return Command("stop")
    match = SAVE.search(said)
    if match:
        return Command("save", clean_name(match.group("name")))
    if SAVE_NO_NAME.match(said):
        return Command("ask_name") if has_draft else None
    if REDO.search(said) or RECORD.search(said):
        return Command("record")
    if has_draft and DISCARD.search(said):
        return Command("discard")
    if LIST.search(said):
        return Command("list")
    if PLAY_DRAFT.match(said):
        return Command("play_draft") if has_draft else None
    # A saved action named anywhere in a short request plays it.
    for name in sorted(library, key=len, reverse=True):
        if name and name in said and len(said) <= len(name) + 8:
            return Command("play", name)
    return None


class CommandRunner:
    """Executes parsed commands against the arm, skill teacher and watcher."""

    def __init__(self, arm, teacher, watcher):
        self.arm = arm
        self.teacher = teacher
        self.watcher = watcher
        self._motion: threading.Thread | None = None
        self.last_error: str | None = None

    @property
    def moving(self) -> bool:
        return self._motion is not None and self._motion.is_alive()

    def _play_in_background(self, play, label: str) -> None:
        if self.moving:
            raise RobotError("还在做上一个动作，请稍等，或者说“停”。")

        def run() -> None:
            try:
                play()
                self.last_error = None
            except Exception as exc:  # reported on the next status poll
                self.last_error = f"{label}没有做完：{exc}"

        self._motion = threading.Thread(target=run, daemon=True)
        self._motion.start()

    def run(self, command: Command) -> str:
        kind = command.kind
        if kind == "stop":
            self.arm.halt()
            return "已停止，机械臂保持当前位置。"
        if kind == "list":
            names = self.teacher.store.names()
            return ("我会：" + "、".join(names) + "。") if names else "动作库还是空的。说“录一个新动作”教我一个吧。"
        if kind == "record":
            if self.watcher.running:
                return "正在录制，请继续做动作。"
            if self.arm.status().get("smooth_tracking"):
                raise RobotError("跟踪还在运行，摄像头会动。请先停止跟踪再录制。")
            self.teacher.discard_draft()
            self.watcher.start("新动作", "auto")
            return "好，3 秒后开始录 5 秒，请站进画面做动作。"
        if self.watcher.running:
            return "还在录制，请等录完。"
        if kind == "ask_name":
            return "好，叫什么名字？可以说“存起来，叫挥手”。"
        if kind == "discard":
            self.teacher.discard_draft()
            return "好，刚才录的不要了。"
        if kind == "save":
            return self.teacher.save_draft(command.name)["message"]
        if kind == "play_draft":
            self.teacher._require_draft()
            self._play_in_background(lambda: self.teacher.play_draft(1.0), "回放")
            return "好，回放刚才录的动作。"
        if kind == "play":
            self.teacher.store.load(command.name)  # unknown name -> RobotError now
            self._play_in_background(lambda: self.teacher.play(command.name, 1.0), command.name)
            return f"好，做“{command.name}”。"
        raise RobotError(f"未知指令：{kind}")
