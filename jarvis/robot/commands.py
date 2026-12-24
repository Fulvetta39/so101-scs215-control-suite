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
import time
from dataclasses import dataclass

from .robot import RobotError
from .skills import clean_name

STOP_WORDS = ("停", "别动", "別動", "不要动", "不要動", "急停", "暂停", "暫停")
STOP_FIRST = re.compile(r"^(停|停下|停止|别动|別動|急停|暂停|暫停)[，,。！!、]")  # "停，别跟着我了"
# "停止追踪吧" ends the face following only; it used to count as "停" and lock the arm.
# What comes after the tracking word does not matter: "面部" was heard as "面補". The
# word itself is often misheard too (追踪 -> 追中, 最终), but only right after "停止".
UNFOLLOW = re.compile(
    r"(停|别|別|不要|不用|取消|结束|結束|关|關)[^，,。]{0,5}?(追踪|追蹤|跟踪|跟蹤|跟随|跟隨|跟(着|著)|(看|盯)(着|著)我)"
    r"|(停止|停掉|取消|结束|結束|关掉|關掉)(对|對)?(我的?)?(人脸|人臉|面部|脸部|臉部)?(的)?(追|最[终終中]|跟|根[踪蹤]|[锥錐椎])"
    r"|(别|別|不要|不用)(再|一直|老是?)?(看|盯)我(的)?(脸|臉)?(了|啦|吧|啊|呀)*$"
)
KEEP_ON = re.compile(r"(别|別|不要|不用)(停|取消|结束|結束|关|關)")
RECORD = re.compile(r"(录|学)(一个|一下|个)?(新)?(动作)|看我(做|的)|跟我学|重新录|重录")
REDO = re.compile(r"重录|重新录|再录")
DISCARD = re.compile(r"(不要|删掉|丢掉|算了).*(这个|刚才)|不存了")
SAVE = re.compile(r"(存|保存|记住|存起来|记下来).{0,4}?(叫|叫做|名字是|名字叫|命名为|为)\s*[“\"']?(?P<name>[^”\"'。！!？?，,]+)")
SAVE_NO_NAME = re.compile(r"^(存|保存|记住|存起来|记下来)(吧|一下|起来)?[。！!]?$")
PLAY_DRAFT = re.compile(r"^(播放|放一下|放一遍|再放一遍|回放|试一下|看看|做一下|做一遍|演示一下)(刚才的|刚刚的|这个)?(动作)?[。！!]?$")
# "就刚刚", "就是刚才录的", "播放刚才拍的那个": only means one thing while a draft waits.
PLAY_JUST_NOW = re.compile(
    r"^(就是?|[这這]?是|播放|放|回放|做)?(一下|一遍)?(你)?[刚剛][刚剛才](你)?[刚剛]?(录|錄|拍|学|學)?(的|好的|那个|那個|这个|這個)*(动作|動作)?[呀啊吧嘛]?$"
)
LIST = re.compile(r"(会|有)(什么|哪些)(动作)?|动作库|学会了(什么|哪些)")


def short_error(exc: BaseException | str) -> str:
    """One short Chinese line for the chat instead of a raw driver message."""
    text = str(exc)
    if "voltage" in text.lower():
        return "供电电压太低，机械臂已停下。请检查电源线。"
    for needle, nice in (
        ("id_=", None),
        ("status packet", None),
        ("Failed to read", None),
        ("Failed to write", None),
    ):
        if needle in text:
            import re

            motor = re.search(r"id_=(\d+)", text)
            which = f"{motor.group(1)} 号" if motor else ""
            return f"{which}舵机没有回应，机械臂已停下。"
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "网络超时，请再说一次。"
    longest = 100 if isinstance(exc, RobotError) else 40  # ours say what to do, and may need two sentences
    if len(text) > longest or any("a" <= c.lower() <= "z" for c in text[:20]):
        return "出错了，已停下。"
    return text


def looks_garbled(text: str) -> bool:
    """Mojibake or noise: too few real Chinese/English/digit characters to act on."""
    text = text.strip()
    if not text or "\ufffd" in text:
        return True
    readable = sum(
        1 for ch in text
        if "\u4e00" <= ch <= "\u9fff" or (ch.isascii() and ch.isalnum()) or ch in "，。？！、 ,.?!～~"
    )
    return readable / len(text) < 0.6


@dataclass(slots=True)
class Command:
    kind: str  # stop, unfollow, record, play_draft, save, ask_name, discard, play, list
    name: str = ""


def _strip(text: str) -> str:
    return re.sub(r"\s+", "", text).strip("。！!？?，,.")


def parse(text: str, library: list[str], has_draft: bool) -> Command | None:
    said = _strip(text)
    if not said:
        return None
    if STOP_FIRST.match(said):
        return Command("stop")
    if UNFOLLOW.search(said) and len(said) <= 16:
        return None if KEEP_ON.search(said) else Command("unfollow")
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
    if has_draft and PLAY_JUST_NOW.match(said):
        return Command("play_draft")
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
        self.home: dict[str, float] | None = None  # pose when voice control first moved the arm
        self._marks: list[dict[str, float]] = []  # where the arm was before each command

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
                self.last_error = short_error(exc)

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

    def perform(self, keyframes) -> None:
        """Compose a motion, keep it as the draft (so it can be saved), play it."""
        arm = self.arm
        start = arm.positions()
        frames = compose_motion(keyframes, start, arm.to_units, arm.clamp_position)
        self.teacher._keep_draft(frames, "composed")
        self._play_in_background(lambda: self.teacher.play_draft(1.0), "这个动作")

    def offsets_from_home(self) -> dict[str, float]:
        """Degrees each joint is away from home (empty before the first move)."""
        home = self.home_pose()
        return {j: round(deg) for j, deg in self._offsets_to(home).items()} if home else {}

    def home_pose(self) -> dict[str, float] | None:
        """The saved pose that faces the person; without one, where the arm first was.

        Where it first was is a poor home: after a restart in the middle of
        something that is just wherever the arm had been left.
        """
        poses = getattr(self.arm, "poses", None)
        return (poses.load().get("face_home") if poses is not None else None) or self.home

    def _offsets_to(self, pose: dict[str, float], joints=None) -> dict[str, float]:
        """Degrees each joint is away from `pose`, leaving out those that are there."""
        now = self.arm.positions()
        away = {j: self.arm.to_degrees(j, now[j] - pose[j]) for j in joints or MOTION_JOINTS}
        return {j: deg for j, deg in away.items() if abs(deg) >= 3}

    def mark(self) -> None:
        """Remember this pose, so "回到刚才的位置" can undo the command that follows."""
        try:
            self._marks.append(self.arm.positions())
        except Exception:  # a flaky read must not cost the command
            return
        del self._marks[:-20]

    def go_back(self, joints=None) -> bool:
        """Return to where the arm was before the last command that moved it."""
        while self._marks:
            if self._offsets_to(self._marks[-1], joints):
                self._go_to(self._marks[-1], joints)
                self._marks.pop()
                return True
            self._marks.pop()
        return False

    def move_and_wait(self, offsets: dict) -> None:
        """Blocking move for the look-and-act loop."""
        self.move(offsets)
        self._wait()

    def _wait(self) -> None:
        while self.moving:
            time.sleep(0.02)
        if self.last_error:
            raise RobotError(self.last_error)

    def pose_text(self) -> str:
        """Each joint: degrees from home and room left to its limits (for the model)."""
        arm = self.arm
        current = arm.positions()
        home = self.home_pose() or current
        parts = []
        for joint in MOTION_JOINTS:
            low, high = arm.settings.joint_limits[joint]
            away = arm.to_degrees(joint, current[joint] - home[joint])
            plus = arm.to_degrees(joint, high - current[joint])
            minus = arm.to_degrees(joint, current[joint] - low)
            parts.append(f"{joint} 离原位 {away:+.0f}°，还能 +{plus:.0f}/-{minus:.0f}°")
        return "；".join(parts)

    def go_home(self, joints=None) -> None:
        home = self.home_pose()
        if home is not None:
            self._go_to(home, joints)

    def level(self) -> None:
        """Back to the height that faces the person, without turning the base."""
        home = self.home_pose()
        if home is not None:
            self._go_to(home, [j for j in MOTION_JOINTS if j != "shoulder_pan"])
            self._wait()

    def _go_to(self, pose: dict[str, float], joints=None) -> None:
        now = self.arm.positions()
        offsets = {j: self.arm.to_degrees(j, pose[j] - now[j]) for j in joints or MOTION_JOINTS}
        # Several joints at once draw the most current: a little slower than single moves.
        self.move(offsets, seconds=min(3.5, max(0.5, max(abs(v) for v in offsets.values()) / 45.0)))

    def move(self, offsets: dict, seconds: float | None = None) -> None:
        """Move joints by the given degrees and stay there (not kept as a draft)."""
        arm = self.arm
        start = arm.positions()
        if self.home is None:
            self.home = dict(start)
        biggest = max([abs(float(v)) for v in offsets.values()] + [10.0])
        key = {**offsets, "seconds": seconds or min(2.5, max(0.4, biggest / 60.0))}
        frames = compose_motion([key], start, arm.to_units, arm.clamp_position, return_home=False)
        skill = {"rate_hz": 30.0, "frames": frames}
        self._play_in_background(lambda: self.teacher.play("移动", 1.0, _skill=skill), "移动")

    def move_gripper(self, up_cm: float, forward_cm: float, left_cm: float) -> str:
        """Carry the gripper some centimetres and stay there; says how far it gets."""
        from .reach import describe, plan_shift

        arm = self.arm
        if arm.stopped:
            raise RobotError("机械臂已停止，请先点恢复。")
        start = arm.positions()
        frames, reached = plan_shift(start, up_cm, forward_cm, left_cm, arm.to_degrees, arm.settings.joint_limits)
        self._play_in_background(
            lambda: self.teacher.play("移动", 1.0, _skill={"rate_hz": 30.0, "frames": frames}), "移动"
        )
        if self.home is None:
            self.home = dict(start)
        return describe(reached, (up_cm, forward_cm, left_cm))

    def turn_servo(self, servo: int, degrees: float) -> str:
        """Turn arm servo 1-5 by some degrees; says how far it can really go."""
        arm = self.arm
        if arm.stopped:
            raise RobotError("机械臂已停止，请先点恢复。")
        joint = MOTION_JOINTS[servo - 1]
        wanted = max(-MAX_OFFSET_DEG, min(MAX_OFFSET_DEG, float(degrees)))
        now = arm.positions()[joint]
        room = arm.to_degrees(joint, arm.clamp_position(joint, now + arm.to_units(joint, wanted)) - now)
        if abs(room) < 2 or room * wanted < 0:
            raise RobotError(f"{servo} 号舵机这个方向已经到头了。")
        self.move({joint: room})
        if abs(room) < abs(wanted) - 2:
            return f"好，{servo} 号舵机转 {abs(room):.0f} 度，再转就到头了。"
        return f"好，{servo} 号舵机转 {abs(room):.0f} 度。"


# --- Motions the model composes itself (e.g. "抬头低头", "点头", "摇头") ----------

MOTION_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MAX_OFFSET_DEG = 120.0  # joint limits still clamp every frame
MAX_MOTION_S = 15.0


def compose_motion(keyframes, start, to_units, clamp_position, rate_hz: float = 30.0, return_home: bool = True):
    """Turn [{joint: degrees offset, "seconds": s}, ...] into smooth frames.

    Offsets are relative to the start pose and capped at ±120°; the motion
    starts at the start pose and, unless return_home is False, ends there. Speed and joint limits are
    enforced again by playback.
    """
    from .robot import JOINTS

    poses = [dict(start)]
    times = [0.0]
    for key in list(keyframes)[:12]:
        seconds = min(max(float(key.get("seconds", 0.6)), 0.25), 4.0)
        pose = dict(start)
        for joint in MOTION_JOINTS:
            if joint in key:
                offset = max(-MAX_OFFSET_DEG, min(MAX_OFFSET_DEG, float(key[joint])))
                pose[joint] = clamp_position(joint, start[joint] + to_units(joint, offset))
        poses.append(pose)
        times.append(times[-1] + seconds)
    if return_home:
        poses.append(dict(start))
        times.append(times[-1] + 0.8)
    if times[-1] > MAX_MOTION_S:
        raise RobotError(f"动作太长（{times[-1]:.0f} 秒），请控制在 {MAX_MOTION_S:.0f} 秒以内。")
    frames = []
    for k in range(1, len(poses)):
        steps = max(1, round((times[k] - times[k - 1]) * rate_hz))
        for i in range(steps):
            s = (i + 1) / steps
            s = s * s * (3 - 2 * s)
            frames.append({j: poses[k - 1][j] + (poses[k][j] - poses[k - 1][j]) * s for j in JOINTS})
    return [dict(start)] + frames
