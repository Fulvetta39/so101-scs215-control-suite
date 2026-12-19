"""井字棋：笔夹在夹爪里，小贾画叉，人画圈。

Calibration is by hand, once per paper position: the operator puts the pen tip
on the four corners of the board and then lifts the arm to a pose that sees the
whole board. Points in between come from the arm's link geometry, pinned to the
taught corners, so errors in the joint zeros or the pen length mostly cancel.

The pen starts `START_CLEARANCE_MM` above the taught height and is lowered by
the operator a millimetre at a time until it draws; it never goes lower than
`MIN_TRIM_MM` below it.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .robot import JOINTS, RobotError

LOGGER = logging.getLogger(__name__)

RATE_HZ = 30.0
LIFT_MM = 25.0
STROKE_MM_S = 30.0
TOUCH_MM_S = 15.0
TRAVEL_MM_S = 80.0
START_CLEARANCE_MM = 5.0
MIN_TRIM_MM, MAX_TRIM_MM = -6.0, 15.0
MARK_HALF = 0.28  # half an X, in cells
HANDS_OFF_S = 1.5
INK_ADDED = 0.015  # share of a cell's middle that must turn dark to be a new mark
CELL_PX = 100

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


# --- Rules -------------------------------------------------------------------


def winner(board: list[str]) -> tuple[str, tuple[int, int, int]] | None:
    for line in LINES:
        a, b, c = (board[i] for i in line)
        if a and a == b == c:
            return a, line
    return None


def best_move(board: list[str], me: str = "X", foe: str = "O") -> int:
    """Perfect play; prefers winning soon, then the centre and corners."""

    def score(b: list[str], turn: str, depth: int) -> int:
        won = winner(b)
        if won:
            return (10 - depth) if won[0] == me else (depth - 10)
        free = [i for i in range(9) if not b[i]]
        if not free:
            return 0
        other = foe if turn == me else me
        results = [score([*b[:i], turn, *b[i + 1 :]], other, depth + 1) for i in free]
        return max(results) if turn == me else min(results)

    free = [i for i in (4, 0, 2, 6, 8, 1, 3, 5, 7) if not board[i]]
    if not free:
        raise RobotError("棋盘已经满了。")
    return max(free, key=lambda i: score([*board[:i], me, *board[i + 1 :]], foe, 1))


# --- Arm geometry (metres; SO101 URDF link lengths, course calibration zeros) --

UPPER = (0.0280, 0.1126)  # (forward, up) from shoulder to elbow with the arm at zero
FOREARM = (0.1349, 0.0052)
TOOL = (0.23, 0.0)  # wrist to pen tip; the exact length hardly matters, see above
SHOULDER = (0.0304, 0.1166)
# LeRobot units where each joint's geometric angle is zero. + pitches down.
ZERO_UNITS = {"shoulder_pan": 0.0, "shoulder_lift": 14.6, "elbow_flex": 2.5, "wrist_flex": 11.6}
PLANAR = ("shoulder_lift", "elbow_flex", "wrist_flex")


class Geometry:
    def __init__(self, to_degrees: Callable[[str, float], float]):
        self.to_degrees = to_degrees

    def _angle(self, joint: str, units: float) -> float:
        return math.radians(self.to_degrees(joint, units - ZERO_UNITS[joint]))

    def tip(self, pose: dict[str, float]) -> np.ndarray:
        """[x forward, y to image left, z up, pitch down] of the pen tip."""
        r, z = SHOULDER
        pitch = 0.0
        for joint, (along, up) in zip(PLANAR, (UPPER, FOREARM, TOOL)):
            pitch += self._angle(joint, pose[joint])
            r += along * math.cos(pitch) + up * math.sin(pitch)
            z += up * math.cos(pitch) - along * math.sin(pitch)
        pan = self._angle("shoulder_pan", pose["shoulder_pan"])
        return np.array([r * math.cos(pan), -r * math.sin(pan), z, pitch])

    def solve(self, target: np.ndarray, seed: dict[str, float]) -> dict[str, float]:
        """Pose whose tip is at the target, starting near `seed`."""
        names = ("shoulder_pan", *PLANAR)
        pose = dict(seed)
        weight = np.array([1.0, 1.0, 1.0, 0.1])
        for _ in range(30):
            error = (target - self.tip(pose)) * weight
            if np.abs(error).max() < 2e-5:
                return pose
            jac = np.zeros((4, 4))
            for k, joint in enumerate(names):
                nudged = {**pose, joint: pose[joint] + 0.01}
                jac[:, k] = (self.tip(nudged) - self.tip(pose)) * weight / 0.01
            step = np.linalg.solve(jac.T @ jac + 1e-12 * np.eye(4), jac.T @ error)
            for joint, delta in zip(names, np.clip(step, -5.0, 5.0)):
                pose[joint] += float(delta)
        raise RobotError("这个位置笔够不到，请把棋盘挪近一点再标定。")


class BoardMap:
    """Board coordinates (u, v in 0..1, corners in taught order) to arm poses."""

    def __init__(self, corners: list[dict[str, float]], geometry: Geometry):
        self.corners = corners
        self.geometry = geometry
        self.tips = [geometry.tip(c) for c in corners]

    def check(self) -> None:
        p = [t[:3] * 1000 for t in self.tips]
        sides = [float(np.linalg.norm(p[(i + 1) % 4] - p[i])) for i in range(4)]
        if min(sides) < 50 or max(sides) > 220:
            raise RobotError("四个角的距离不对：棋盘边长要在 6 到 20 厘米之间，请重新标四个角。")
        if abs(sides[0] - sides[2]) > 0.3 * max(sides) or abs(sides[1] - sides[3]) > 0.3 * max(sides):
            raise RobotError("四个角连起来不像方形，请按顺序重新标四个角。")
        if abs(p[0][2] - p[1][2] + p[2][2] - p[3][2]) > 20:
            raise RobotError("四个角不在一个平面上，请重新标：笔尖都要轻轻碰到纸。")

    def side_mm(self) -> float:
        p = [t[:3] * 1000 for t in self.tips]
        return sum(float(np.linalg.norm(p[(i + 1) % 4] - p[i])) for i in range(4)) / 4

    def pose(self, u: float, v: float, height_mm: float) -> dict[str, float]:
        w = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
        seed = {j: sum(k * c[j] for k, c in zip(w, self.corners)) for j in JOINTS}
        target = sum(k * t for k, t in zip(w, self.tips))
        target = target + np.array([0.0, 0.0, height_mm / 1000.0, 0.0])
        return self.geometry.solve(target, seed)

    def strokes(self, strokes, trim_mm: float) -> list[dict[str, float]]:
        """Frames that hover in, draw each (u0, v0, u1, v1) line, and hover out."""
        side = self.side_mm()
        up = trim_mm + LIFT_MM
        frames: list[dict[str, float]] = []
        at = None

        def go(to, speed: float) -> None:
            nonlocal at
            start = at if at is not None else to
            length = math.hypot(math.hypot(to[0] - start[0], to[1] - start[1]) * side, to[2] - start[2])
            steps = max(1, math.ceil(length / speed * RATE_HZ))
            for i in range(1, steps + 1):
                frames.append(self.pose(*(a + (b - a) * i / steps for a, b in zip(start, to))))
            at = to

        for u0, v0, u1, v1 in strokes:
            go((u0, v0, up), TRAVEL_MM_S)
            go((u0, v0, trim_mm), TOUCH_MM_S)
            go((u1, v1, trim_mm), STROKE_MM_S)
            go((u1, v1, up), TOUCH_MM_S * 2)
        return frames


def centre(cell: int) -> tuple[float, float]:
    return (cell % 3 + 0.5) / 3, (cell // 3 + 0.5) / 3


def cross(cell: int) -> list[tuple[float, float, float, float]]:
    u, v = centre(cell)
    h = MARK_HALF / 3
    return [(u - h, v - h, u + h, v + h), (u + h, v - h, u - h, v + h)]


def winning_stroke(line: tuple[int, int, int]) -> list[tuple[float, float, float, float]]:
    (u0, v0), (u1, v1) = centre(line[0]), centre(line[2])
    du, dv = (u1 - u0) * 0.15, (v1 - v0) * 0.15
    return [(u0 - du, v0 - dv, u1 + du, v1 + dv)]


GRID = [(1 / 3, 0, 1 / 3, 1), (2 / 3, 1, 2 / 3, 0), (0, 1 / 3, 1, 1 / 3), (1, 2 / 3, 0, 2 / 3)]


# --- Reading the paper ---------------------------------------------------------


def ink(jpeg: bytes, corners_px) -> list[float]:
    """How dark the middle of each cell is drawn on, 0..1."""
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise RobotError("没有拿到摄像头画面。")
    h, w = grey.shape
    source = np.float32([[x * w, y * h] for x, y in corners_px])
    n = 3 * CELL_PX
    flat = cv2.warpPerspective(grey, cv2.getPerspectiveTransform(source, np.float32([[0, 0], [n, 0], [n, n], [0, n]])), (n, n))
    paper = cv2.medianBlur(flat, 51).astype(np.float32)  # paper brightness, shadows included
    dark = flat < 0.82 * paper
    margin = int(CELL_PX * 0.17)
    return [
        float(dark[r * CELL_PX + margin : (r + 1) * CELL_PX - margin, c * CELL_PX + margin : (c + 1) * CELL_PX - margin].mean())
        for r in range(3)
        for c in range(3)
    ]


def new_marks(before: list[float], now: list[float], board: list[str]) -> list[int]:
    return [i for i in range(9) if not board[i] and now[i] - before[i] > INK_ADDED]


# --- The game ------------------------------------------------------------------


class TicTacToe:
    """Calibration, drawing and turns. Long steps run inside `SeeActLoop.start`."""

    def __init__(self, arm, teacher, frame: Callable[[], bytes], path: Path, *, settle_s: float = 0.8):
        self.arm = arm
        self.teacher = teacher
        self.frame = frame
        self.path = Path(path)
        self.settle_s = settle_s
        self.corners: list[dict[str, float] | None] = [None] * 4
        self.look: dict[str, float] | None = None
        self.image: list[list[float]] | None = None
        self.trim_mm = START_CLEARANCE_MM
        self.board = [""] * 9
        self.playing = False
        self.paper: list[float] = [0.0] * 9  # ink seen after the last move
        self._load()

    # Calibration

    def _load(self) -> None:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            corners, look = saved["corners"], saved["look"]
            poses = [p for p in [*corners, look] if p is not None]
            if len(corners) != 4 or any(not math.isfinite(float(p[j])) for p in poses for j in JOINTS):
                raise ValueError("bad pose")
            self.corners, self.look, self.image = corners, look, saved["image"]
            self.trim_mm = min(MAX_TRIM_MM, max(MIN_TRIM_MM, float(saved["trim_mm"])))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            LOGGER.warning("Ignoring unreadable board calibration %s", self.path)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"corners": self.corners, "look": self.look, "image": self.image, "trim_mm": self.trim_mm}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        temporary.replace(self.path)

    def status(self) -> dict:
        return {
            "guiding": self.arm.guiding,
            "corners": [c is not None for c in self.corners],
            "look": self.look is not None,
            "image": self.image,
            "trim_mm": self.trim_mm,
            "ready": self.missing() is None,
            "playing": self.playing,
            "board": self.board,
        }

    def missing(self) -> str | None:
        if any(c is None for c in self.corners):
            return "还没标好棋盘的四个角"
        if self.look is None:
            return "还没设看棋盘的位置"
        if self.image is None:
            return "还没在画面里点棋盘的四个角"
        return None

    def teach(self, what: str) -> str:
        """Remember where the operator is holding the arm: "0".."3" or "look"."""
        if not self.arm.guiding:
            raise RobotError("请先点“放松手臂”，再用手扶着它标位置。")
        pose = self.arm.guided_positions()
        if what == "look":
            self.look = pose
            self.image = None
        else:
            index = int(what)
            corners = list(self.corners)
            corners[index] = pose
            if all(c is not None for c in corners):
                BoardMap(corners, self._geometry()).check()
            else:
                self.trim_mm = START_CLEARANCE_MM
            self.corners = corners
            self.trim_mm = max(self.trim_mm, START_CLEARANCE_MM)  # the height may have changed
        self.playing = False
        self._save()
        return "记住了。"

    def forget_corners(self) -> None:
        self.corners = [None] * 4
        self.playing = False
        self._save()

    def set_image(self, points) -> None:
        points = [[min(1.0, max(0.0, float(v))) for v in p] for p in points]
        if len(points) != 4 or any(len(p) != 2 for p in points):
            raise RobotError("请在画面里依次点四个角。")
        area = abs(cv2.contourArea(np.float32(points)))
        if area < 0.02 or not cv2.isContourConvex(np.float32(points)):
            raise RobotError("点的四个角不像方形，请按标定时的顺序重新点。")
        self.image = points
        self._save()

    def adjust(self, delta_mm: float) -> float:
        delta = max(-1.0, min(1.0, float(delta_mm)))
        self.trim_mm = min(MAX_TRIM_MM, max(MIN_TRIM_MM, self.trim_mm + delta))
        self._save()
        return self.trim_mm

    # Motion

    def _geometry(self) -> Geometry:
        return Geometry(self.arm.to_degrees)

    def _play(self, frames: list[dict[str, float]]) -> None:
        if self.arm.stopped:
            raise RobotError("已经停下了。")
        self.teacher.play("下棋", 1.0, _skill={"rate_hz": RATE_HZ, "frames": frames})

    def _look(self) -> list[float]:
        self._play([self.look, self.look])
        time.sleep(self.settle_s)
        return self._read()

    def _read(self) -> list[float]:
        shots = []
        for _ in range(3):
            shots.append(ink(self.frame(), self.image))
            time.sleep(self.settle_s / 4)
        return [float(np.median(cell)) for cell in zip(*shots)]

    def draw(self, strokes, extra_mm: float = 0.0) -> None:
        """Plan the whole path first, so an unreachable point moves nothing."""
        board = BoardMap(self.corners, self._geometry())
        board.check()
        frames = board.strokes(strokes, self.trim_mm + extra_mm)
        for frame in frames:
            for joint in JOINTS:
                if joint != "gripper" and abs(self.arm.clamp_position(joint, frame[joint]) - frame[joint]) > 0.5:
                    raise RobotError("这个位置笔够不到，请把棋盘挪近一点再标定。")
        if self.arm.grip_goal is None and not self.arm.grip()["held"]:
            raise RobotError("夹爪里没有笔，请先放好笔。")
        self._play([self.look, *frames, self.look])

    def _require_ready(self) -> None:
        missing = self.missing()
        if missing:
            raise RobotError(f"{missing}，请先打开井字棋页面设置。")
        if self.arm.guiding:
            raise RobotError("手臂还是放松的，请先点“扶好了，锁住”。")

    # Steps, each run in the background with `note` showing progress

    def test_cross(self, note, extra_mm: float = 0.0) -> str:
        self._require_ready()
        note("我试画一个叉，手先离开")
        time.sleep(HANDS_OFF_S)
        self.draw(cross(4), extra_mm)
        return "画完了。没碰到纸就点“低一点”，压得太重就点“高一点”。"

    def draw_grid(self, note) -> str:
        self._require_ready()
        note("我来画棋盘，手先离开")
        time.sleep(HANDS_OFF_S)
        self.draw(GRID)
        return "棋盘画好了。"

    def start(self, me_first: bool, note) -> str:
        self._require_ready()
        self.playing = False
        self.board = [""] * 9
        note("我先看看棋盘，手先离开")
        time.sleep(HANDS_OFF_S)
        self.paper = self._look()
        if new_marks([0.0] * 9, self.paper, self.board):
            return "棋盘上好像已经有东西了，请换一张空棋盘，再说“下井字棋”。"
        self.playing = True
        if me_first:
            return self._my_turn(note)
        return "你先下，画圈。画好把手拿开，说“我下好了”。"

    def human_moved(self, note) -> str:
        self._require_ready()
        if not self.playing:
            return "现在没有在下棋，说“下井字棋”就开始。"
        note("我看看你下在哪")
        seen = self._look()
        fresh = new_marks(self.paper, seen, self.board)
        if not fresh:
            return "我没看到新画的圈，画大一点、粗一点，再说“我下好了”。"
        if len(fresh) > 1:
            return "我看到不止一个新的圈，是不是手还挡着？拿开再说一次“我下好了”。"
        self.board[fresh[0]] = "O"
        self.paper = seen
        ended = self._result()
        return ended or self._my_turn(note)

    def _result(self) -> str | None:
        won = winner(self.board)
        if won is None and all(self.board):
            self.playing = False
            return "下满了，平局！再来一盘吗？"
        if won is None:
            return None
        self.playing = False
        return "你连成三个了，你赢了！" if won[0] == "O" else "我连成三个了，我赢了！"

    def _my_turn(self, note) -> str:
        cell = best_move(self.board)
        note("轮到我了，手先离开")
        time.sleep(HANDS_OFF_S)
        try:
            self.draw(cross(cell))
        except Exception:
            self.playing = False  # half a cross on the paper: this board is spoiled
            raise
        self.board[cell] = "X"
        time.sleep(self.settle_s)
        seen = self._read()
        drawn = seen[cell] - self.paper[cell] > INK_ADDED
        self.paper = seen
        ended = self._result()
        faint = "" if drawn else "我这一笔好像没画清楚，麻烦你帮我描一下。"
        if ended:
            won = winner(self.board)
            if won:
                note("我连成线了，划一下")
                self.draw(winning_stroke(won[1]))
            return faint + ended
        return faint + "我下好了，该你了。画好把手拿开，说“我下好了”。"
