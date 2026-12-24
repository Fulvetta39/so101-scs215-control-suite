"""帮我找东西: sweep the wrist camera over the desk, stop at the named object.

The program owns the sweep, so it looks at the same places every time; the
vision model only answers one question per picture: is it here, and where?
Viewpoints are absolute (degrees from the anchor pose), so clamped or uneven
moves do not add up.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from .see_act import CLEAR_VIEW_Y, _image_part, aim_offsets

LOGGER = logging.getLogger(__name__)

PANS = (-70.0, -35.0, 0.0, 35.0, 70.0)  # + = image right; the view is ~55 degrees wide
TILTS = (35.0, 10.0)  # + = look down: the desk first, then higher up
MAX_AIMS = 3

SYSTEM = """你是机械臂“小贾”的眼睛，图片是腕部摄像头现在的画面。判断用户要找的东西在不在画面里，然后调用 report。
- 只有真的看见了才算 visible=true；看不清、只是有点像，都算 false，宁可漏掉也不要认错。
- 被你自己的夹爪挡住一部分，但露出来的部分认得出就是它，也算 true，x、y 给露出部分的位置。
- 用户说了颜色、大小等特征时，必须符合才算。
- 可见时给出它中心的位置 x、y（0～1000，左上角 0,0，右下角 1000,1000）；有好几个时选最清楚的一个。
- where 用一句很短的简体中文说它在什么旁边或什么上面，只写画面里看得到的，例如“在键盘右边”。
- 画面下边中间露出来的白色夹爪和它夹着的笔是你自己身上的，不算要找的东西，也不要拿它当位置参照。"""

REPORT = {
    "type": "function",
    "function": {
        "name": "report",
        "description": "报告要找的东西在不在画面里。",
        "parameters": {
            "type": "object",
            "properties": {
                "visible": {"type": "boolean"},
                "x": {"type": "number", "description": "中心横坐标 0～1000"},
                "y": {"type": "number", "description": "中心纵坐标 0～1000"},
                "where": {"type": "string"},
            },
            "required": ["visible"],
        },
    },
}


class Stopped(Exception):
    pass


class ObjectFinder:
    def __init__(
        self,
        client: Any,
        model: str,
        *,
        frame: Callable[[], bytes],
        angles: Callable[[], dict[str, float]],
        move: Callable[[dict], None],
        stopped: Callable[[], bool],
        settle_s: float = 0.6,
    ):
        with_options = getattr(client, "with_options", None)
        self.client = with_options(timeout=15, max_retries=1) if with_options else client
        self.model = model
        self.frame = frame
        self.angles = angles  # {"shoulder_pan", "wrist_flex"} in degrees from the anchor
        self.move = move
        self.stopped = stopped
        self.settle_s = settle_s

    def find(self, target: str, note: Callable[[str], None]) -> str:
        """Returns the sentence to say. Raises on servo or network failure."""
        LOGGER.info("find: %s", target)
        try:
            return self._find(target, note)
        except Stopped:
            return "好，不找了。"

    def _find(self, target: str, note: Callable[[str], None]) -> str:
        start = self.angles()
        for view in [None, *self._route(start)]:  # None: it may already be in view
            if view is not None and not self._go(view):
                continue  # already there, or against a joint limit
            seen = self._look(target)
            if seen:
                note("好像看到了，我对准看看")
                seen = self._centre(target, seen)
            if seen:
                where = str(seen.get("where") or "").strip().rstrip("。")
                return f"找到{target}了，{where}。" if where else f"找到{target}了，就在我看着的地方。"
            if view is None:
                note("这边没有，我转着找找")
        self._go(start)
        return f"我转了一圈，没看到{target}。你可以换个说法，或者把它放到桌上再让我找。"

    def _route(self, start: dict[str, float]) -> list[dict[str, float]]:
        """Sweep each row end to end, entering from the nearer side."""
        pans = list(PANS)
        if start["shoulder_pan"] > 0:
            pans.reverse()
        route = []
        for tilt in TILTS:
            route += [{"shoulder_pan": pan, "wrist_flex": tilt} for pan in pans]
            pans.reverse()
        return route

    def _go(self, view: dict[str, float]) -> bool:
        """Turn to an absolute view; False if the camera did not really move."""
        self._check()
        before = self.angles()
        offsets = {j: deg - before[j] for j, deg in view.items() if abs(deg - before[j]) >= 2}
        if not offsets:
            return False
        self._turn(offsets)
        after = self.angles()
        return any(abs(after[j] - before[j]) >= 5 for j in view)

    def _turn(self, offsets: dict[str, float]) -> None:
        self.move(offsets)
        self._check()
        time.sleep(self.settle_s)

    def _check(self) -> None:
        if self.stopped():
            raise Stopped

    def _centre(self, target: str, seen: dict) -> dict | None:
        """Aim at it and look again; None means the first sighting was wrong."""
        for _ in range(MAX_AIMS):
            offsets, _note = aim_offsets(seen, CLEAR_VIEW_Y)
            if not offsets:
                return seen
            self._turn(offsets)
            again = self._look(target)
            if not again:
                return None
            seen = again
        return seen

    def _look(self, target: str) -> dict | None:
        self._check()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [_image_part(self.frame()), {"type": "text", "text": f"要找的东西：{target}"}]},
            ],
            tools=[REPORT],
            tool_choice={"type": "function", "function": {"name": "report"}},
            temperature=0.1,
            extra_body={"enable_thinking": False},
        )
        self._check()
        calls = response.choices[0].message.tool_calls
        try:
            result = json.loads(calls[0].function.arguments) if calls else {}
        except json.JSONDecodeError:
            result = {}
        visible = result.get("visible") is True
        try:
            visible = visible and all(0 <= float(result[k]) <= 1000 for k in ("x", "y"))
        except (KeyError, TypeError, ValueError):
            visible = False
        LOGGER.info("find look: %s", result if visible else "not here")
        return result if visible else None
