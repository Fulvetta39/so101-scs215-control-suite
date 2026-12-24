"""Look-and-act loop: the model sees the camera after every move.

For anything that needs eyes ("看看我指的地方桌上有什么", "找一下杯子",
"看着我"), a vision model gets the current wrist-camera frame plus where each
joint is and how much room it has, and answers with one tool call: move some
joints, or finish with a sentence for the user. After a move it gets a new
frame, and so on, until it finishes or runs out of steps.

The arm itself still enforces the joint limits, the playback speed cap and the
stop button; the loop checks the stop latch before every step. No frames are
kept: only the latest two images are sent, older ones become a text stub.
"""

from __future__ import annotations

import base64
import logging
import math
import re
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .sums import asks_sum, with_sum

LOGGER = logging.getLogger(__name__)

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# Plain-language move parameters -> (joint, sign). The model kept mixing up
# signs with raw joint names, so it only ever says "turn right 30" etc.
DIRECTIONS = {
    "turn_right": ("shoulder_pan", 1.0),
    "look_down": ("wrist_flex", 1.0),
    "raise_arm": ("shoulder_lift", 1.0),
    "stretch_forearm_down": ("elbow_flex", 1.0),
    "roll_clockwise": ("wrist_roll", 1.0),
}
DIRECTION_HELP = {
    "turn_right": "底座往右转的度数（画面往右看）；往左就写负数",
    "look_down": "手腕低头的度数（画面往下看，看桌面）；抬头就写负数",
    "raise_arm": "大臂抬起的度数（摄像头升高）；放低就写负数",
    "stretch_forearm_down": "小臂往下伸的度数（摄像头往前下方伸）；往上折就写负数",
    "roll_clockwise": "手腕顺时针转的度数（画面会旋转，一般不用）",
}

SYSTEM = """你是“小贾”，一台放在桌上的 SO101 机械臂，摄像头装在手腕末端，图片就是摄像头现在看到的画面。
你要通过一步步转动关节、看新画面，来完成用户的要求。每一步必须调用且只调用一个工具：
- move：转动（单位度，相对当前姿态），转完会给你新画面。只有两个参数：turn_right（往右转，负数往左）、look_down（低头往下看，负数抬头往上看）。一次可以转很多度。
- aim：把画面里某个东西转到画面正中间。只要给出它现在在画面里的位置 x、y（0～1000，左上角是 0,0，右下角是 1000,1000），转多少度由程序算，比你自己猜准确。
- follow_finger：顺着用户手指在画面里的指向转过去 degrees 度。手指方向由手部识别程序精确测量，不用你判断左右。
- finish：任务完成或做不到时，对用户说最后的话。

要领：
- 要对准/看着/居中某个东西或某个人（“看着我”“把我的脸放中间”“对准那个杯子”）→ 用 aim，每看到新画面就再报一次位置，直到程序告诉你已经居中，再 finish。不要用 move 猜方向。
- 只有当它确实在画面中间（x、y 都在 400～600 之间）时，才能说“已经在中间了”。
- 画面里看不到目标时绝对不能用 aim 编位置，要先用 move 大步找（比如找人就抬头、左右转），看到了再 aim。
- 只是问“你看到了什么/这是什么/面前有什么”，而且现在的画面就能回答，就直接 finish，不要转。
- 想看桌面：look_down 用正数（20～40 度），再根据画面微调。
- 状态里的关节名：shoulder_pan=左右，wrist_flex=低头/抬头，用来判断还能转多少。
- 问的是手本身（比了几根手指、比的数字几、什么手势、手里拿着什么）：手在画面里就直接看手回答（finish），不要转；手不完整就用 aim 对准手。
- 只有用户说“看我指的方向/地方”时，才是要你顺着手指去找：第一步必须用 follow_finger（一般 30～40 度），不要自己判断手指朝哪边（人的右边在画面里是左边，很容易弄反）。转完手离开画面是正常的；如果还没看到被指的那片桌面，可以再 follow_finger 一次（程序会沿用上次测到的方向），或者用 move 微调，直到看到被指的东西。follow_finger 已经包含了低头。还没看到被指的东西时，用 follow_finger 继续沿这个方向转；看到了再用 aim 对准。被指的东西在手指延长线上，转过去后就在画面中间附近，不要去挑画面边上的东西。
- 每步的 say 用一句很短的简体中文口语，说你在干什么（会显示给用户），finish 的 say 是最终回答，一两句完整的话，适合朗读。必须直接回答用户问的那个问题：问相加、相减、一共多少、哪个大，就要算出来并说出结果，不能只报看到的数字，也不要只回一个数字。例：“你左手比了 3，右手比了 5，加起来是 8。”问看到什么、有什么时，把看得清的东西的名字都说出来就行（“有鼠标和耳机盒。”），不要描述颜色、材质和细节，除非用户问。
- 画面下边中间露出来的白色夹爪和它夹着的笔是你自己身上的，不是桌上的东西，没问到就不用提。它会挡住画面下边：东西只露出一点、像是被夹爪挡住时，用 look_down 10～15 度，它就会往上移露出来；不要当作没看到，也不要转去别处找。
- 不要编造画面里没有的东西；看不清就说看不清。
- 用户说的“我”是用户本人，“你”是你（小贾）。回答时用“你”称呼用户、用“我”称呼自己，不要把用户说成“我”。"""

SAY = {"type": "string", "description": "一句简短的中文。"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "转动关节并停住，然后看新画面。",
            "parameters": {
                "type": "object",
                "properties": {"say": SAY, **{k: {"type": "number", "description": DIRECTION_HELP[k]} for k in ("turn_right", "look_down")}},
                "required": ["say"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "aim",
            "description": "给出目标在当前画面里的位置，程序把它转到画面中央。",
            "parameters": {
                "type": "object",
                "properties": {
                    "say": SAY,
                    "x": {"type": "number", "description": "目标中心的横坐标，0=最左，1000=最右"},
                    "y": {"type": "number", "description": "目标中心的纵坐标，0=最上，1000=最下"},
                },
                "required": ["say", "x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "follow_finger",
            "description": "测量用户手指在画面里的指向，并顺着这个方向转 degrees 度。",
            "parameters": {
                "type": "object",
                "properties": {"say": SAY, "degrees": {"type": "number", "description": "沿手指方向转多少度，一般 30～40"}},
                "required": ["say", "degrees"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "结束，对用户说最终回答。",
            "parameters": {"type": "object", "properties": {"say": SAY}, "required": ["say"]},
        },
    },
]


@dataclass(slots=True)
class SeeActState:
    running: bool = False
    task: str = ""
    lines: list[dict] = field(default_factory=list)  # {"id", "kind": step|final|error, "text"}
    error: str | None = None


class SeeActLoop:
    """Runs one look-and-act task at a time in a background thread."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        frame: Callable[[], bytes],
        pose: Callable[[], str],
        move: Callable[[dict], None],
        stopped: Callable[[], bool],
        pointing: Callable[[], dict] | None = None,
        angles: Callable[[], tuple[float, float]] | None = None,
        max_steps: int = 10,
        settle_s: float = 0.5,
    ):
        self.client = client
        self.model = model
        self.frame = frame
        self.pose = pose
        self.move = move
        self.stopped = stopped
        self.pointing = pointing
        self.angles = angles  # real (shoulder_pan, wrist_flex) in degrees
        self.max_steps = max_steps
        self.settle_s = settle_s
        self.state = SeeActState()
        self._next_id = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "task": self.state.task,
                "lines": list(self.state.lines[-30:]),
            }

    def _add(self, kind: str, text: str) -> None:
        with self._lock:
            self._next_id += 1
            self.state.lines.append({"id": self._next_id, "kind": kind, "text": text})

    def start(
        self,
        task: str,
        on_done: Callable[[str], None] | None = None,
        runner: Callable[[str, Callable[[str], None]], str] | None = None,
    ) -> None:
        """`runner(task, note)` replaces the model-driven loop (see find.py)."""
        if self.running:
            raise RuntimeError("我还在做上一件事，请稍等，或者说“停”。")
        with self._lock:
            self.state = SeeActState(task=task)  # lines now belong to this task only
        self._thread = threading.Thread(target=self._run, args=(task, on_done, runner), daemon=True)
        self._thread.start()

    def _image(self) -> dict:
        return _image_part(self.frame())

    def _run(self, task: str, on_done, runner=None) -> None:
        final = ""
        try:
            final = runner(task, lambda text: self._add("step", text)) if runner else self.run(task)
            self._add("final", final)
        except Exception as exc:  # shown in the chat
            from .commands import short_error

            final = short_error(exc)
            self.state.error = final
            self._add("error", final)
        if on_done:
            on_done(final)

    def _look_along_finger(self, task: str) -> str:
        from .point_look import NO_FINGER, PointLook

        measured = self.pointing()
        if not measured.get("found"):
            return NO_FINGER
        self._add("step", "顺着你的手指看过去")
        if self.angles is not None:
            start = self.angles()

            def turned() -> tuple[float, float]:
                now = self.angles()
                return now[0] - start[0], now[1] - start[1]

            return PointLook(self, measured, turned).run(task) or "已经停下了。"
        # No joint readings: trust the commands.
        total, move = [0.0, 0.0], self.move

        def counted(offsets: dict) -> None:
            move(offsets)
            total[0] += offsets.get("shoulder_pan", 0.0)
            total[1] += offsets.get("wrist_flex", 0.0)

        self.move = counted
        try:
            return PointLook(self, measured, lambda: (total[0], total[1])).run(task) or "已经停下了。"
        finally:
            self.move = move

    def run(self, task: str) -> str:
        finger: tuple[float, float] | None = None  # last measured image direction
        LOGGER.info("see_act task: %s", task)
        if self.pointing and is_pointing_task(task):
            return self._look_along_finger(task)
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    self._image(),
                    {"type": "text", "text": f"用户说：{task}\n当前关节：{self.pose()}"},
                ],
            },
        ]
        for step in range(self.max_steps):
            if self.stopped():
                return "已经停下了。"
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="required",
                temperature=0.2,
                extra_body={"enable_thinking": False},
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return (message.content or "").strip() or "我没想好怎么做。"
            call = message.tool_calls[0]
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            say = str(args.pop("say", "") or "").strip()
            name = call.function.name
            LOGGER.info("see_act step %d: %s %s", step + 1, name, {k: v for k, v in args.items()})
            if name not in ("move", "aim", "follow_finger"):
                return with_sum(task, say) or "好了。"
            centered_note = ""
            if name == "follow_finger":
                measured = self.pointing() if self.pointing else {"found": False}
                tip = None
                if measured.get("found"):
                    finger, tip = (float(measured["dx"]), float(measured["dy"])), _tip(measured)
                if finger is None:
                    offsets, centered_note = {}, "没测到手指在指方向（手要在画面里，伸直食指）。"
                else:
                    offsets, centered_note = finger_offsets(finger, args.get("degrees", 30), tip)
            elif name == "aim":
                offsets, centered_note = aim_offsets(args)
            else:
                offsets = directions_to_joints(args)
            if say:
                self._add("step", say)
            result = centered_note or "没有关节要转。"
            if offsets:
                self.move(offsets)
                time.sleep(self.settle_s)
                result = "已转动。" + centered_note
            if self.stopped():
                return "已经停下了。"
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": name, "arguments": call.function.arguments or "{}"},
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        self._image(),
                        {"type": "text", "text": f"这是转动后的新画面（第 {step + 2} 步）。当前关节：{self.pose()}"},
                    ],
                }
            )
            _forget_old_images(messages, keep=2)
        return "我转了好几次还是没完成，你可以再指一下，或者说得更具体些。"


# How far the wrist camera's view moves per joint degree, measured as
# "degrees per full image width/height". Rough lens figures; AIM_GAIN < 1 so a
# step undershoots instead of overshooting, and the next frame corrects it.
PAN_DEG_PER_WIDTH = 55.0
FLEX_DEG_PER_HEIGHT = 35.0
AIM_GAIN = 0.85
CENTER_TOLERANCE = 0.08  # fraction of the image
CLEAR_VIEW_Y = 0.38  # objects go a little above the middle: the gripper hides the lower part


_POINTING = re.compile(r"(指的|指着|指著|指向|指过去|指過去|指这|指這|指那|手指|我指|[这這那]个方向|[这這那]個方向|[这這那]边|[这這那]邊)")
_GESTURE = re.compile(r"(比的|比了|比个|比個|比划|比劃|手势|手勢|几根|幾根|数字|數字)")


def is_pointing_task(task: str) -> bool:
    """"看看我指的地方" yes; "我比的数字几" no."""
    return bool(_POINTING.search(task)) and not _GESTURE.search(task) and not asks_sum(task)


def _tip(measured: dict) -> tuple[float, float] | None:
    return (float(measured["x"]), float(measured["y"])) if "x" in measured and "y" in measured else None


def finger_offsets(direction: tuple[float, float], degrees, tip: tuple[float, float] | None = None) -> tuple[dict[str, float], str]:
    """Centre the view on a spot `degrees` along the finger (+x image right, +y down).

    What a finger points at lies, in the picture, on the line that starts at the
    fingertip, however far away it is. So the turn follows that line from the
    tip. Without a tip (the hand has left the picture) the line is the one the
    view is already on, so it goes on from the centre. Direction and tip are
    shares of the image size, and the image is wider than tall: both must become
    degrees first or the angle comes out wrong.
    """
    try:
        size = max(5.0, min(60.0, float(degrees)))
    except (TypeError, ValueError):
        size = 30.0
    right, down = direction[0] * PAN_DEG_PER_WIDTH, direction[1] * FLEX_DEG_PER_HEIGHT
    length = math.hypot(right, down)
    if length < 1e-6:
        return {}, "没测到手指在指方向（手要在画面里，伸直食指）。"
    right, down = right / length, down / length
    x, y = tip or (0.5, 0.5)
    pan = (x - 0.5) * PAN_DEG_PER_WIDTH + size * right  # + pan = toward image right
    flex = (y - 0.5) * FLEX_DEG_PER_HEIGHT + size * down  # + flex = look down
    offsets = {joint: value for joint, value in (("shoulder_pan", pan), ("wrist_flex", flex)) if abs(value) >= 1.0}
    side = ("下" if down > 0.35 else "上" if down < -0.35 else "") + ("左" if right < -0.2 else "右" if right > 0.2 else "")
    return offsets, (
        f"手指指向画面{side or '前'}方，已顺着指尖那条线转过去，被指的东西应该就在新画面正中间附近，"
        "优先看中间的，不要去挑边上的东西。"
    )


def aim_offsets(args: dict, centre_y: float = 0.5) -> tuple[dict[str, float], str]:
    """Image position (0..1000) of the target -> joint offsets that centre it."""
    try:
        x = min(1000.0, max(0.0, float(args.get("x")))) / 1000.0
        y = min(1000.0, max(0.0, float(args.get("y")))) / 1000.0
    except (TypeError, ValueError):
        return {}, "没有给出位置。"
    dx, dy = x - 0.5, y - centre_y
    if abs(dx) < CENTER_TOLERANCE and abs(dy) < CENTER_TOLERANCE:
        return {}, "目标已经在画面中央。"
    offsets: dict[str, float] = {}
    if abs(dx) >= CENTER_TOLERANCE:
        offsets["shoulder_pan"] = AIM_GAIN * PAN_DEG_PER_WIDTH * dx  # + pan = image right
    if abs(dy) >= CENTER_TOLERANCE:
        offsets["wrist_flex"] = AIM_GAIN * FLEX_DEG_PER_HEIGHT * dy  # + flex = look down
    return offsets, "请看新画面，目标是否已到中央（x、y 在 400～600）。"


def _image_part(jpeg: bytes) -> dict:
    data = base64.b64encode(jpeg).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def directions_to_joints(args: dict) -> dict[str, float]:
    """{"turn_right": -30, "look_down": 20} -> joint offsets in degrees."""
    offsets: dict[str, float] = {}
    for key, value in args.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if key in DIRECTIONS and abs(value) >= 0.5:
            joint, sign = DIRECTIONS[key]
            offsets[joint] = offsets.get(joint, 0.0) + sign * value
    return offsets


def _forget_old_images(messages: list[dict], keep: int) -> None:
    seen = 0
    for message in reversed(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for i, part in enumerate(content):
            if part.get("type") == "image_url":
                seen += 1
                if seen > keep:
                    content[i] = {"type": "text", "text": "[较早的画面已省略]"}
