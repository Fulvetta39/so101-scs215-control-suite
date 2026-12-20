"""看我指的地方: follow the line of the finger step by step and say what lies on it.

The program owns the route and draws the finger's line into every picture, so
the model only says what the line meets. Left to steer, it picked things at the
edge of the view, and went elsewhere when the gripper hid half of the object.
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Callable

import cv2
import numpy as np

from .see_act import CLEAR_VIEW_Y, FLEX_DEG_PER_HEIGHT, PAN_DEG_PER_WIDTH, _image_part, aim_offsets

LOGGER = logging.getLogger(__name__)

STOPS_DEG = (15.0, 35.0, 55.0, 75.0)  # along the finger, from its tip
UNCOVER_DEG = 10.0  # looking this much lower lifts things from behind the gripper
MAX_AIMS = 2
OFF_LINE_DEG = 15.0  # further from the finger's line than this is something else
NEAR_LINE_DEG = 6.0  # this close, one sighting is enough
NO_FINGER = "我没看清你的手指。把手伸到画面里，食指伸直，再说一次。"

SYSTEM = """你是机械臂“小贾”的眼睛。用户用手指指着一个东西。图片是腕部摄像头顺着手指转过去之后的画面，红色箭头线是程序画的，表示手指所指的方向，真实世界里没有这条线。调用 report 报告。
- 用户指的是红线穿过的、或离红线最近的那个东西，通常是沿箭头方向遇到的第一个。不要挑离红线远的东西，哪怕它更显眼。
- 画面最下边中间（大约 x 250～720、y 750 以下）有两块白色圆头、带深色边的东西，那是你自己的夹爪，可能还夹着笔、绑着橡皮筋，会挡住一部分桌面。它永远不是答案，answer 里也不要提它。红线上除了它没有别的东西，就是 seen=false、covered=true。用户的手和胳膊也不是答案。
- 东西被夹爪挡住一部分、只露出一点，也算看到：seen=true、covered=true，x、y 给露出部分的位置，能认出多少说多少。
- 用户问桌上有什么时，只算机械臂所在的这张桌子，也就是夹爪下方、离镜头近的台面。床、床单、被子、椅子、地板、柜子和上面的东西都不算，画面里只有这些就是 seen=false。
- 只有桌面、没有东西，或完全看不到，才是 seen=false；如果红线正好通到夹爪后面，covered=true。
- answer 先看用户问的是哪一种：
  · 问那个方向“有什么/有哪些东西”→ 把画面里这张桌子上看得清的东西都说出来，先说红线上的，再说旁边的，例如“那边有鼠标和耳机盒。”x、y 仍然给红线上那个东西的位置。
  · 问“我指的是什么/这是什么”→ 只说红线上的那一个，例如“你指的是鼠标。”
  · 问颜色、大小、牌子、用途等别的 → 直接回答那个问题，例如“是白色的。”
- answer 用一句很短但完整的简体中文口语，适合读出来。说到东西时只说名字，用户没问的颜色、材质、形状、零件和细节都不要说，除非有两个同样的东西要区分。用户看不到红线，answer 里不要提红线。看不清就说看不清，不要编。"""

REPORT = {
    "type": "function",
    "function": {
        "name": "report",
        "description": "报告手指所指的东西。",
        "parameters": {
            "type": "object",
            "properties": {
                "seen": {"type": "boolean"},
                "covered": {"type": "boolean", "description": "是否被夹爪挡住了一部分"},
                "x": {"type": "number", "description": "那个东西中心的横坐标 0～1000"},
                "y": {"type": "number", "description": "纵坐标 0～1000"},
                "answer": {"type": "string"},
            },
            "required": ["seen", "covered", "answer"],
        },
    },
}


class PointLook:
    """One look along a measured finger. `turned` gives the degrees (pan, flex) since it was measured."""

    def __init__(self, loop, measured: dict, turned: Callable[[], tuple[float, float]]):
        self.loop = loop
        self.turned = turned
        x, y = float(measured.get("x", 0.5)), float(measured.get("y", 0.5))
        self.tip = ((x - 0.5) * PAN_DEG_PER_WIDTH, (y - 0.5) * FLEX_DEG_PER_HEIGHT)
        right, down = float(measured["dx"]) * PAN_DEG_PER_WIDTH, float(measured["dy"]) * FLEX_DEG_PER_HEIGHT
        length = math.hypot(right, down) or 1.0
        self.along = (right / length, down / length)

    def spot(self, degrees: float) -> tuple[float, float]:
        """Where a point that far along the finger is in the picture now, in shares."""
        pan, flex = self.turned()
        return (
            0.5 + (self.tip[0] + degrees * self.along[0] - pan) / PAN_DEG_PER_WIDTH,
            0.5 + (self.tip[1] + degrees * self.along[1] - flex) / FLEX_DEG_PER_HEIGHT,
        )

    def run(self, task: str) -> str | None:
        """The answer, or None when stopped."""
        for number, degrees in enumerate(STOPS_DEG):
            x, y = self.spot(degrees)
            if not self._turn((x - 0.5) * PAN_DEG_PER_WIDTH, (y - CLEAR_VIEW_Y) * FLEX_DEG_PER_HEIGHT, 5.0) and number:
                break  # as far as the arm goes
            seen = self._look(task)
            if seen and not seen["seen"] and seen["covered"]:
                self._turn(0.0, UNCOVER_DEG)
                seen = self._look(task)
            if seen is None:
                return None
            if seen["seen"]:
                answer = self._centre(task, seen)
                if answer or self.loop.stopped():
                    return answer
        return "我顺着你指的方向看了，没看到什么东西。你可以靠近一点再指一下。"

    def _off_line(self, seen: dict) -> float:
        """Degrees between a reported position and the finger's line."""
        try:
            x, y = float(seen["x"]) / 1000, float(seen["y"]) / 1000
        except (KeyError, TypeError, ValueError):
            return 0.0  # no position given: believe the answer
        tip = self.spot(0.0)
        right, down = (x - tip[0]) * PAN_DEG_PER_WIDTH, (y - tip[1]) * FLEX_DEG_PER_HEIGHT
        return abs(right * self.along[1] - down * self.along[0])

    def _centre(self, task: str, seen: dict) -> str | None:
        """The answer once it is in clear view; None if it was a mistake (or stopped)."""
        sure = self._off_line(seen) <= NEAR_LINE_DEG
        for _ in range(MAX_AIMS):
            offsets, _note = aim_offsets(seen, CLEAR_VIEW_Y) if "x" in seen and "y" in seen else ({}, "")
            if not offsets or not self._turn(offsets.get("shoulder_pan", 0.0), offsets.get("wrist_flex", 0.0)):
                break
            again = self._look(task)
            if again is None:
                return None
            if not again["seen"]:
                if not sure:
                    return None  # off to the side and gone at a second look: go on along the line
                break  # it was there a moment ago: keep the first answer, do not wander off
            seen = again
        return seen["answer"] or "我看到了，但认不出是什么。"

    def _turn(self, pan: float, flex: float, least: float = 1.0) -> bool:
        """False if the arm moved less than `least` degrees."""
        offsets = {j: v for j, v in (("shoulder_pan", pan), ("wrist_flex", flex)) if abs(v) >= 1.0}
        if not offsets or self.loop.stopped():
            return False
        before = self.turned()
        self.loop.move(offsets)
        time.sleep(self.loop.settle_s)
        return math.dist(before, self.turned()) >= least

    def _look(self, task: str) -> dict | None:
        if self.loop.stopped():
            return None
        response = self.loop.client.chat.completions.create(
            model=self.loop.model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    _image_part(draw_line(self.loop.frame(), self.spot(0.0), self.spot(70.0))),
                    {"type": "text", "text": f"用户说：{task}"},
                ]},
            ],
            tools=[REPORT],
            tool_choice={"type": "function", "function": {"name": "report"}},
            temperature=0.1,
            extra_body={"enable_thinking": False},
        )
        if self.loop.stopped():
            return None
        calls = response.choices[0].message.tool_calls
        try:
            result = json.loads(calls[0].function.arguments) if calls else {}
        except json.JSONDecodeError:
            result = {}
        off, turned = self._off_line(result), self.turned()
        LOGGER.info("point look after turning %.0f, %.0f: %s, %.0f degrees off the line", *turned,
                    {k: result.get(k) for k in ("seen", "covered", "x", "y")}, off)
        return {
            **result,
            "seen": result.get("seen") is True and off <= OFF_LINE_DEG,
            "covered": result.get("covered") is True,
            "answer": str(result.get("answer") or "").strip(),
        }


def draw_line(jpeg: bytes, start: tuple[float, float], end: tuple[float, float]) -> bytes:
    """The picture with the finger's line on it, broken up so it hides little."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    if image is None:
        return jpeg
    h, w = image.shape[:2]
    a, b = np.array(start) * (w, h), np.array(end) * (w, h)
    length = float(np.linalg.norm(b - a))
    count = max(1, int(length / 60))
    for k in range(count):  # an arrow every 60 pixels
        p, q = a + (b - a) * k / count, a + (b - a) * (k + 0.55) / count
        if -50 < p[0] < w + 50 and -50 < p[1] < h + 50:
            cv2.arrowedLine(image, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.35)
    done, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return data.tobytes() if done else jpeg
