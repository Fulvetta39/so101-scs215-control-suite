"""井字棋：笔夹在夹爪里，小贾画叉，人画圈。棋盘可以放在标定区域里的任何位置。

Calibration is by hand, once per table: the operator puts the pen tip on the
four corners of any rectangular sheet, then lifts the arm to a pose that sees
all of it. The corners of a real sheet form a flat rectangle on the desk, which
pins down the arm's joint zeros, the pen length and the sheet's size; the same four corners clicked in the picture tie the camera
to the table. From then on the board is found in the picture before every move.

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
STROKE_MM_S = 20.0
TOUCH_MM_S = 15.0
TRAVEL_MM_S = 80.0
ENTRY_MM = 10.0  # the last stretch down is a slope, already moving along the stroke
ENTRY_LEAD_MM = 6.0  # sideways travel on that slope; drawn too if the paper is met early
END_EXTRA_MM = 3.0  # the pen stops short of the end of a cross's stroke by about this much
SETTLE_S = 0.5  # hover before going down: the servos trail the command by a good few mm
START_CLEARANCE_MM = 5.0
MIN_TRIM_MM, MAX_TRIM_MM = -6.0, 60.0
MARK_HALF = 0.38  # half a stroke of an X, in cells
CROSS_LEAN = math.radians(50)  # between a stroke of an X and the line to the arm's base
HANDS_OFF_S = 1.5
INK_ADDED = 0.015  # share of a cell's middle that must turn dark to be a new mark
CROSS_INK = 0.05  # a whole cross is about 0.1, a few dots from a pen held too high 0.025
CELL_PX = 100
TILT_AT_MM = (-30.0, 0.0, 30.0)  # nearer, middle, further than the middle of the sheet
LOWER_MM = 3.0  # for another try where the pen did not write
MAX_TILT_MM = 12.0
# Measured on the real camera 2026-12-20: a thin pen line is 0.55-0.82 of the
# paper's brightness, blank paper never below 0.97.
DARK = 0.9
SHEET_MM = (100.0, 330.0)  # sides of a sheet that makes sense as a play area
DESK_SPREAD = 0.01  # m; the sheet lies on the desk the arm stands on
BOARD_MM = (50.0, 160.0)  # side of a board that can be read and drawn on
OWN_BOARD_MM = 100.0  # side of the board the arm draws itself
PRESS_MM = 1.5  # how far the arm may be pushed up by the paper while drawing
RISE_DEG_S = 30.0  # on the way back to the viewing pose
FOREARM_LATE = 0.35  # share of that way during which only the upper arm moves
PLACE_BOARD_S = 40.0  # time to slide a badly placed board into view
LOOK_DEG = 1.0  # how exactly the arm should stand in the viewing pose; positions are read from there
BACK_DEG = 2.5  # any worse and the board would be misplaced by centimetres
MAX_LEAN_DEG = 6.0  # how far beyond the viewing pose a sagging joint may be sent
FLATTER_DEG = (0.0, 5.0, 10.0, 15.0)  # flatter pen while lifted: that is where the reach ends first
FIRST_INK = 0.04  # the opening circle has nothing to be compared with: no smudge or shadow
# Where the gripper and the pen are in the picture from the viewing pose (shares).
GRIPPER = [[0.27, 1.0], [0.34, 0.77], [0.40, 0.75], [0.42, 0.69], [0.48, 0.69], [0.54, 0.79], [0.66, 0.77], [0.74, 1.0]]
VIEW_MM = (230.0, 160.0, 330.0)  # width of the picture on the table, to find a board in a pose not measured yet
NEW_POSE_DEG = 12.0  # an arm this close to a pose is standing in it, sagging; it once sank 5 degrees
PAPER_MOVED_MM = 5.0  # the pen dragged the paper along
MISS_MM = 3.0  # a mark this close to its place needs no correction
MARK_MAX_MM = 36.0  # larger than any cross: several marks seen as one
MAX_SHIFT_MM = 50.0  # a pen that moved further has to be calibrated again
NEARER = 0.30  # the same toward the arm, where it reaches easily
OUTSIDE = 0.10  # how far past the sheet (share of its size) the pen may go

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
TOOL = (0.23, 0.0)  # wrist to pen tip, roughly; calibration finds the rest
SHOULDER = (0.0304, 0.1166)
# LeRobot units where each joint's geometric angle is zero. + pitches down.
ZERO_UNITS = {"shoulder_pan": 0.0, "shoulder_lift": 14.6, "elbow_flex": 2.5, "wrist_flex": 11.6}
PLANAR = ("shoulder_lift", "elbow_flex", "wrist_flex")


class Geometry:
    """`fix`: shoulder, elbow, wrist zero errors (degrees), pen length and drop error (m)."""

    def __init__(self, to_degrees: Callable[[str, float], float], fix=(0.0, 0.0, 0.0, 0.0, 0.0)):
        self.to_degrees = to_degrees
        self.fix = tuple(float(v) for v in fix)

    def _angle(self, joint: str, units: float) -> float:
        return math.radians(self.to_degrees(joint, units - ZERO_UNITS[joint]))

    def tip(self, pose: dict[str, float]) -> np.ndarray:
        """[x forward, y to image left, z up, pitch down] of the pen tip."""
        r, z = SHOULDER
        pitch = 0.0
        tool = (TOOL[0] + self.fix[3], TOOL[1] + self.fix[4])
        for joint, off, (along, up) in zip(PLANAR, self.fix, (UPPER, FOREARM, tool)):
            pitch += self._angle(joint, pose[joint]) + math.radians(off)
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
        raise RobotError("这个位置笔够不到，请把棋盘挪近一点。")


FIX_SPREAD = np.array([6.0, 6.0, 6.0, 0.03, 0.03])  # how wrong each part of `fix` may plausibly be


def fit_sheet(corners: list[dict[str, float]], to_degrees) -> tuple[Geometry, float, float]:
    """Arm corrections (and sheet size) that make the taught corners a flat rectangle."""

    def tips(fix):
        return [Geometry(to_degrees, fix).tip(c)[:3] for c in corners]

    def side(points, a: int, b: int) -> float:
        return float(np.linalg.norm(points[a] - points[b]))

    def miss(guess) -> np.ndarray:  # metres
        points, (width, height) = tips(guess[:5]), guess[5:]
        diagonal = math.hypot(width, height)
        wants = ((0, 1, width), (2, 3, width), (1, 2, height), (3, 0, height), (0, 2, diagonal), (1, 3, diagonal))
        heights = np.array([q[2] for q in points])
        return np.r_[[side(points, a, b) - want for a, b, want in wants], heights - heights.mean()]

    def residual(guess) -> np.ndarray:
        desk = np.mean([q[2] for q in tips(guess[:5])])
        return np.r_[miss(guess) / 0.002, guess[:5] / FIX_SPREAD, desk / DESK_SPREAD]

    start = tips(np.zeros(5))
    guess = np.r_[np.zeros(5), (side(start, 0, 1) + side(start, 2, 3)) / 2, (side(start, 1, 2) + side(start, 3, 0)) / 2]
    nudge = np.array([0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5, 1e-5])
    reach = np.r_[FIX_SPREAD, 0.05, 0.05]
    for _ in range(60):
        now = residual(guess)
        jac = np.stack([(residual(guess + nudge * (np.arange(7) == k)) - now) / nudge[k] for k in range(7)], axis=1)
        step = np.linalg.lstsq(jac, -now, rcond=None)[0]
        guess = guess + np.clip(step, -reach, reach)
        if np.abs(step / reach).max() < 1e-5:
            break
    worst = float(np.abs(miss(guess)).max() * 1000)
    width, height = guess[5:] * 1000
    LOGGER.info("Sheet %.0f x %.0f mm, worst mismatch %.1f mm, fix %s", width, height, worst, np.round(guess[:5], 3))
    if worst > 6.0 or np.abs(guess[:5] / FIX_SPREAD).max() > 3.5:
        raise RobotError("这四个角连不成一张长方形的纸")
    if not SHEET_MM[0] <= min(width, height) <= max(width, height) <= SHEET_MM[1]:
        raise RobotError(f"标的范围是 {width / 10:.0f}×{height / 10:.0f} 厘米，每边要在 10 到 33 厘米之间")
    return Geometry(to_degrees, guess[:5]), float(width), float(height)


def _homography(source, target) -> np.ndarray:
    return cv2.getPerspectiveTransform(np.float32(source), np.float32(target))


def _through(matrix: np.ndarray, points) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), matrix.astype(np.float64)).reshape(-1, 2)


UNIT = [[0, 0], [1, 0], [1, 1], [0, 1]]


class Sheet:
    """The calibrated area. Positions on it are (x, y) in mm from its first corner."""

    def __init__(self, corners: list[dict[str, float]], to_degrees):
        self.corners = corners
        self.geometry, self.width, self.height = fit_sheet(corners, to_degrees)
        self.tips = [self.geometry.tip(c) for c in corners]
        self.shift = (0.0, 0.0)  # mm (outward, left) added because the pen moved in the gripper
        self.tilt = (0.0, 0.0, 0.0)  # mm, at TILT_AT_MM
        self.middle = self._reach((self.width / 2, self.height / 2)) * 1000.0

    def height_at(self, reach_mm: float) -> float:
        """Pen height correction: the arm sags more the further it reaches."""
        return float(np.interp(reach_mm - self.middle, TILT_AT_MM, self.tilt))

    def outline(self) -> list[list[float]]:
        return [[u * self.width, v * self.height] for u, v in UNIT]

    def pose(self, x: float, y: float, height_mm: float, spare_mm: float = 0.0, flatter_deg: float = 0.0) -> dict[str, float]:
        u, v = x / self.width, y / self.height
        edge = (min(self.width, max(0.0, x)), min(self.height, max(0.0, y)))
        most = NEARER if self._reach((x, y)) < self._reach(edge) - 0.003 else OUTSIDE
        du, dv = most + spare_mm / self.width, most + spare_mm / self.height
        if not (-du <= u <= 1 + du and -dv <= v <= 1 + dv):
            raise RobotError("棋盘超出标定的范围了，请往中间挪一点。")
        w = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
        seed = {j: sum(k * c[j] for k, c in zip(w, self.corners)) for j in JOINTS}
        target = sum(k * t for k, t in zip(w, self.tips))
        out = target[:2] / np.linalg.norm(target[:2])
        dx, dy = (self.shift[0] * out + self.shift[1] * np.array([-out[1], out[0]])) / 1000.0
        target = target + np.array([dx, dy, height_mm / 1000.0, -math.radians(flatter_deg)])
        return self.geometry.solve(target, seed)

    def _ground(self, x: float, y: float) -> np.ndarray:
        """(forward, left) of a sheet point as the arm sees it, in metres."""
        u, v = x / self.width, y / self.height
        w = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
        return sum(k * t[:2] for k, t in zip(w, self.tips))

    def _reach(self, point) -> float:
        return float(np.linalg.norm(self._ground(*point)))

    def miss(self, wanted, seen) -> tuple[float, float]:
        """How far (outward, left) in mm a mark landed from where it was wanted."""
        here = self._ground(*wanted)
        off = (self._ground(*seen) - here) * 1000.0
        out = here / np.linalg.norm(here)
        return float(off @ out), float(off @ np.array([-out[1], out[0]]))

    def _cross(self, middle, half: float):
        """An X turned so that both of its strokes run toward the arm's base."""
        x, y = (float(c) for c in middle)
        here = self._ground(x, y)
        slope = np.stack([self._ground(x + 1, y) - here, self._ground(x, y + 1) - here], axis=1)
        home = np.linalg.solve(slope, -here)  # direction to the base, on the sheet
        angle = math.atan2(home[1], home[0])
        for lean in (CROSS_LEAN, -CROSS_LEAN):
            dx, dy = half * math.cos(angle + lean), half * math.sin(angle + lean)
            more = 1 + END_EXTRA_MM / half
            yield [[x - dx, y - dy], [x + dx * more, y + dy * more]]

    def strokes(self, board, lines, trim_mm: float) -> list[dict[str, float]]:
        """Frames that hover in, draw each mark, and hover out.

        A mark is a (u0, v0, u1, v1) line or a (u, v) centre of an X, in board
        units. Every stroke is pulled toward the arm: pushed away, the pen
        swivels in the gripper. For the same reason the pen never comes straight
        down: it leans outward, so pressing it down alone makes the tip skid away.
        """
        for flatter in FLATTER_DEG:
            try:
                return self._strokes(board, lines, trim_mm, flatter)
            except RobotError as exc:
                problem = exc
        raise problem

    def _strokes(self, board, lines, trim_mm: float, flatter: float) -> list[dict[str, float]]:
        """`flatter`: degrees the pen leans out when lifted, fading to none at the paper."""
        place = _homography(UNIT, board)
        half = MARK_HALF / 3 * sum(math.dist(board[i], board[(i + 1) % 4]) for i in range(4)) / 4
        segments = []
        for mark in lines:
            if len(mark) == 2:
                segments += self._cross(_through(place, [mark])[0], half)
            else:
                segments.append(_through(place, [mark[:2], mark[2:]]).tolist())
        frames: list[dict[str, float]] = []
        at = None

        def go(to, speed: float) -> None:
            nonlocal at
            start = at if at is not None else to
            steps = max(1, math.ceil(math.dist(start, to) / speed * RATE_HZ))
            for i in range(1, steps + 1):
                x, y, above = (a + (b - a) * i / steps for a, b in zip(start, to))
                paper = trim_mm + self.height_at(self._reach((x, y)) * 1000.0)
                frames.append(self.pose(x, y, paper + above, ENTRY_MM, flatter * above / LIFT_MM))
            at = to

        for ends in segments:
            (x0, y0), (x1, y1) = sorted(ends, key=self._reach, reverse=True)
            back = ENTRY_LEAD_MM / max(math.dist((x0, y0), (x1, y1)), 1e-6)
            xe, ye = x0 + (x0 - x1) * back, y0 + (y0 - y1) * back
            self.pose(x0, y0, trim_mm)  # the mark itself must lie on the sheet
            go((xe, ye, LIFT_MM), TRAVEL_MM_S)
            frames.extend([frames[-1]] * round(SETTLE_S * RATE_HZ))
            go((xe, ye, ENTRY_MM), TOUCH_MM_S * 2)
            frames.extend([frames[-1]] * round(SETTLE_S * RATE_HZ))
            go((x0, y0, 0.0), TOUCH_MM_S)
            go((x1, y1, 0.0), STROKE_MM_S)
            # Lifting at once cut the end off every stroke: an X came out as a V.
            frames.extend([frames[-1]] * round(SETTLE_S * RATE_HZ))
            go((x1, y1, LIFT_MM), TOUCH_MM_S * 2)
        return frames


def _square(middle, side: float) -> list[list[float]]:
    return [[middle[0] + (u - 0.5) * side, middle[1] + (v - 0.5) * side] for u, v in UNIT]


def centre(cell: int) -> tuple[float, float]:
    return (cell % 3 + 0.5) / 3, (cell // 3 + 0.5) / 3


def cross(cell: int) -> list[tuple[float, float]]:
    return [centre(cell)]


def winning_stroke(line: tuple[int, int, int]) -> list[tuple[float, float, float, float]]:
    (u0, v0), (u1, v1) = centre(line[0]), centre(line[2])
    du, dv = (u1 - u0) * 0.15, (v1 - v0) * 0.15
    return [(u0 - du, v0 - dv, u1 + du, v1 + dv)]


GRID = [
    (0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0),
    (1 / 3, 0, 1 / 3, 1), (2 / 3, 1, 2 / 3, 0), (0, 1 / 3, 1, 1 / 3), (1, 2 / 3, 0, 2 / 3),
]


# --- Reading the paper ---------------------------------------------------------


def _grey(jpeg: bytes) -> np.ndarray:
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise RobotError("没有拿到摄像头画面。")
    return grey


def _dark(grey: np.ndarray, corners_px) -> np.ndarray:
    """The board seen straight on, True where something is drawn."""
    h, w = grey.shape
    n = 3 * CELL_PX
    flat = cv2.warpPerspective(
        grey, _homography([[x * w, y * h] for x, y in corners_px], [[0, 0], [n, 0], [n, n], [0, n]]), (n, n)
    )
    paper = cv2.medianBlur(flat, 51).astype(np.float32)  # paper brightness, shadows included
    return flat < DARK * paper


def ink(jpeg: bytes, corners_px) -> list[float]:
    """How much of the middle of each cell is drawn on, 0..1."""
    dark = _dark(_grey(jpeg), corners_px)
    margin = int(CELL_PX * 0.17)
    return [
        float(dark[r * CELL_PX + margin : (r + 1) * CELL_PX - margin, c * CELL_PX + margin : (c + 1) * CELL_PX - margin].mean())
        for r in range(3)
        for c in range(3)
    ]


def _has_inner_lines(dark: np.ndarray) -> bool:
    for image in (dark, dark.T):
        for k in (CELL_PX, 2 * CELL_PX):
            band = image[:, k - 12 : k + 12].any(axis=1)
            if band[10:-10].mean() < 0.6:
                return False
    return True


def _sharpen(quad: np.ndarray, outline: np.ndarray) -> np.ndarray | None:
    """Corners as crossings of the side lines: shaving the whiskers rounded them."""
    sides = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        along = (b - a) / np.linalg.norm(b - a)
        offset = outline - a
        share = offset @ along / np.linalg.norm(b - a)
        near = np.abs(offset[:, 0] * along[1] - offset[:, 1] * along[0]) < 6
        points = outline[near & (share > 0.2) & (share < 0.8)]
        if len(points) < 5:
            return None
        dx, dy, x, y = cv2.fitLine(np.float32(points), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        sides.append((dy, -dx, dy * x - dx * y))
    corners = []
    for i in range(4):
        (a1, b1, c1), (a2, b2, c2) = sides[i - 1], sides[i]
        if abs(a1 * b2 - a2 * b1) < 0.1:
            return None
        corners.append(np.linalg.solve([[a1, b1], [a2, b2]], [c1, c2]))
    return np.array(corners)


def find_board(jpeg: bytes, to_sheet: np.ndarray) -> list[list[float]] | None:
    """Corners (image shares, 0..1) of a framed 3x3 board lying on the sheet plane.

    `to_sheet` maps image shares to mm on the table, so only something that is
    really square and board-sized on the table counts.
    """
    grey = _grey(jpeg)
    h, w = grey.shape
    lines = cv2.adaptiveThreshold(cv2.GaussianBlur(grey, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 5)  # 9 missed the real board in half the pictures
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(lines, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        if cv2.contourArea(contour) < 0.01 * h * w:
            continue
        # Lines drawn past the corners leave whiskers: fill the shape, shave them off.
        mask = np.zeros_like(grey)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        size = max(5, int(math.sqrt(cv2.contourArea(contour)) * 0.06)) | 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not shapes:
            continue
        outline = max(shapes, key=cv2.contourArea)
        hull = cv2.convexHull(outline)
        for share in (0.02, 0.03, 0.045, 0.06):
            quad = cv2.approxPolyDP(hull, share * cv2.arcLength(hull, True), True)
            if len(quad) <= 4:
                break
        if len(quad) != 4:
            continue
        quad = _sharpen(quad.reshape(4, 2).astype(float), outline.reshape(-1, 2).astype(float))
        if quad is None:
            continue
        corners = [[float(x) / w, float(y) / h] for x, y in quad]
        table = _through(to_sheet, corners)
        sides = [math.dist(table[i], table[(i + 1) % 4]) for i in range(4)]
        across = (math.dist(table[0], table[2]), math.dist(table[1], table[3]))
        if not BOARD_MM[0] <= min(sides) <= max(sides) <= BOARD_MM[1]:
            continue
        if min(sides) < 0.8 * max(sides) or min(across) < 0.85 * max(across):
            continue
        if not _has_inner_lines(_dark(grey, corners)):
            continue
        if best is None or sum(sides) > best[0]:
            best = (sum(sides), corners)
    if best is None:
        return None
    corners = best[1]
    if cv2.contourArea(np.float32(corners), oriented=True) < 0:
        corners = corners[::-1]
    return corners


def _thin_lines(grey: np.ndarray) -> np.ndarray:
    """Pen lines on paper, not the broad dark shapes of the gripper and the pen."""
    soft = cv2.GaussianBlur(grey, (3, 3), 0)
    paper = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return (soft < DARK * paper) & (paper > 0.6 * np.median(paper))


def _lines_on_sheet(lines: np.ndarray, to_sheet: np.ndarray) -> np.ndarray:
    h, w = lines.shape
    y, x = np.nonzero(lines)
    return _through(to_sheet, np.c_[x / w, y / h]) if len(x) else np.zeros((0, 2))


def _drift(old: np.ndarray, new: np.ndarray, most: int = 30) -> tuple[int, int]:
    """Pixels (x, y) the old lines moved: the arm never returns to quite the same view."""
    if old[most:-most, most:-most].sum() < 200:
        return 0, 0  # blank paper
    blur = [cv2.GaussianBlur(a.astype(np.float32), (9, 9), 0) for a in (old, new)]
    score = cv2.matchTemplate(blur[1], blur[0][most:-most, most:-most], cv2.TM_CCORR)
    x, y = cv2.minMaxLoc(score)[3]
    return x - most, y - most


def find_new_mark(before: np.ndarray, after: np.ndarray, to_sheet: np.ndarray, wanted) -> list[float] | None:
    """Middle (mm on the sheet) of what was drawn between two grey pictures."""
    old, new = _thin_lines(before), _thin_lines(after)
    dx, dy = _drift(old, new)
    new = cv2.warpAffine(new.astype(np.uint8), np.float32([[1, 0, -dx], [0, 1, -dy]]), new.shape[::-1]) > 0
    fresh = new & ~(cv2.dilate(old.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    count, label = cv2.connectedComponents(cv2.dilate(fresh.astype(np.uint8), np.ones((13, 13), np.uint8)))
    pieces = [_lines_on_sheet(fresh & (label == k), to_sheet) for k in range(1, count)]
    pieces = sorted((s for s in pieces if len(s) > 15), key=len, reverse=True)
    best, most = None, 40  # pixels; less is noise
    while pieces:
        # The two strokes of a cross do not always meet: take them together.
        mark, left = pieces[0], []
        for spots in pieces[1:]:
            both = np.r_[mark, spots]
            if np.ptp(both, axis=0).max() <= MARK_MAX_MM:
                mark = both
            else:
                left.append(spots)
        pieces = left
        low, high = mark.min(axis=0), mark.max(axis=0)
        middle = (low + high) / 2
        size = max(high - low)
        if len(mark) > most and 6.0 <= size <= MARK_MAX_MM and math.dist(middle, wanted) <= MAX_SHIFT_MM:
            best, most = middle.tolist(), len(mark)
            LOGGER.info("New mark %.0f x %.0f mm at %s, wanted %s", *(high - low), np.round(middle), np.round(wanted))
    return best


def pressed_mm(trace) -> float | None:
    """How far the paper held the pen tip above where it was sent, in mm.

    Compared with the hover well above, where the arm only sags.
    """
    if not trace:
        return None
    sent = np.array([a for a, _ in trace])
    real = np.array([b for _, b in trace])
    height = sent[:, 2] - sent[:, 2].min()
    lag = real - sent
    down, hover = height < 1.5, np.abs(height - LIFT_MM) < 1.5  # any lower it may touch already
    if down.sum() < 3 or hover.sum() < 3:
        return None
    pressed = float(np.median(lag[down, 2]) - np.median(lag[hover, 2]))
    LOGGER.info("Pen: held up %.1f mm", pressed)
    edges = np.flatnonzero(np.diff(np.r_[False, down, False].astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):  # each stroke, (forward, left) of the arm's base
        LOGGER.info(
            "Stroke sent %s to %s, real %s to %s",
            *(np.round(path[k, :2]) for path in (sent, real) for k in (a, b - 1)),
        )
    return pressed


def same_order(corners, before):
    """Start the corner list where `before` did, so cells keep their numbers."""
    turns = [corners[k:] + corners[:k] for k in range(4)]
    return min(turns, key=lambda c: sum(math.dist(a, b) for a, b in zip(c, before)))


def _like(corners, before):
    """same_order for another camera pose: only the shape's way round counts."""
    middle, size = np.mean(before, axis=0), np.std(before, axis=0)
    own = (np.array(corners) - np.mean(corners, axis=0)) / np.std(corners, axis=0)
    turns = [np.roll(own, -k, axis=0) for k in range(4)]
    wanted = (np.array(before) - middle) / size
    best = min(range(4), key=lambda k: float(np.linalg.norm(turns[k] - wanted)))
    return corners[best:] + corners[:best]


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
        self.image: list[list[float]] | None = None  # where the camera sees the sheet's corners
        self.seen_board: list[list[float]] | None = None  # the board in the last picture
        self.next_look: dict[str, float] | None = None  # a new viewing pose, not measured yet
        self.trim_mm = START_CLEARANCE_MM
        self.tilt = [0.0, 0.0, 0.0]
        self.shift = [0.0, 0.0]  # see Sheet.shift; learned from where marks really land
        self.sheet: Sheet | None = None  # set while the four corners make sense
        self.problem: str | None = None  # why they do not
        self.board = [""] * 9
        self.playing = False
        self.pressed: float | None = None  # see pressed_mm, for the last mark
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
            out, left = (float(v) for v in saved.get("shift_mm", (0.0, 0.0)))
            if math.hypot(out, left) <= MAX_SHIFT_MM:  # false for nan too
                self.shift = [out, left]
            after = saved.get("next_look")
            if after is not None and all(math.isfinite(float(after[j])) for j in JOINTS):
                self.next_look = after
            tilt = [float(v) for v in saved.get("tilt_mm", (0.0, 0.0, 0.0))]
            if len(tilt) == 3 and all(abs(v) <= MAX_TILT_MM for v in tilt):
                self.tilt = tilt
            self._fit()
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            LOGGER.warning("Ignoring unreadable board calibration %s", self.path)

    def _fit(self) -> None:
        self.sheet = self.problem = None
        if all(c is not None for c in self.corners):
            try:
                self.sheet = Sheet(self.corners, self.arm.to_degrees)
                self.sheet.shift = tuple(self.shift)
                self.sheet.tilt = tuple(self.tilt)
            except (RobotError, np.linalg.LinAlgError) as exc:
                self.problem = str(exc) if isinstance(exc, RobotError) else "这四个角连不成一张长方形的纸"

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        saved = {"corners": self.corners, "look": self.look, "image": self.image, "trim_mm": self.trim_mm, "shift_mm": self.shift, "tilt_mm": self.tilt, "next_look": self.next_look}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        for tries in range(10):
            try:
                temporary.replace(self.path)
                return
            except PermissionError:  # Windows: a virus scanner has the file open for a moment
                if tries == 9:
                    raise
                time.sleep(0.05)

    def status(self) -> dict:
        return {
            "guiding": self.arm.guiding,
            "corners": [c is not None for c in self.corners],
            "look": self.look is not None,
            "size_cm": [round(self.sheet.width / 10), round(self.sheet.height / 10)] if self.sheet else None,
            "problem": self.problem,
            "image": self.image,
            "seen_board": self.seen_board,
            "trim_mm": self.trim_mm,
            "ready": self.missing() is None,
            "playing": self.playing,
            "board": self.board,
        }

    def missing(self) -> str | None:
        if any(c is None for c in self.corners):
            return "还没标好纸的四个角"
        if self.sheet is None:
            return self.problem
        if self.look is None:
            return "还没设看桌面的位置"
        if self.image is None:
            return "还没在画面里点纸的四个角"
        return None

    def teach(self, what: str) -> str:
        """Remember where the operator is holding the arm: "0".."3" or "look"."""
        if not self.arm.guiding:
            raise RobotError("请先点“放松手臂”，再用手扶着它标位置。")
        pose = self.arm.guided_positions()
        if what == "look":
            self.look = pose
            self.image = self.next_look = None
        else:
            # Always keep the new point: refusing it would leave no way to
            # replace a wrong set one corner at a time.
            self.corners = [pose if k == int(what) else c for k, c in enumerate(self.corners)]
            self.trim_mm = max(self.trim_mm, START_CLEARANCE_MM)  # the height may have changed
            self.shift = [0.0, 0.0]  # the new corners include however the pen sits now
            self.tilt = [0.0, 0.0, 0.0]
            self._fit()
        self.playing = False
        self._save()
        if what != "look" and self.sheet is not None:
            width, height = self.status()["size_cm"]
            return f"四个角都对上了，量出来大约 {width}×{height} 厘米。"
        if what != "look" and self.problem:
            return f"{self.problem}。把四个角按顺序再标一遍，或者点“清空重标”。"
        return "记住了。"

    def forget(self) -> None:
        """Start the calibration over."""
        self.corners = [None] * 4
        self.look = self.image = self.seen_board = self.next_look = None
        self.trim_mm = START_CLEARANCE_MM
        self.tilt = [0.0, 0.0, 0.0]
        self.shift = [0.0, 0.0]
        self.playing = False
        self._fit()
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

    def _rise(self, start: dict[str, float]) -> list[dict[str, float]]:
        """Frames from a pose to the viewing pose on which the pen only goes up.

        The forearm has to come down while the upper arm goes up. With all joints
        at the same speed the pen sank from 25 to 7 mm above the paper first, and
        with the arm's sag it dug in. So the upper arm leads.
        """
        turn = {j: self.look[j] - start[j] for j in JOINTS}
        degrees = max(abs(self.arm.to_degrees(j, d)) for j, d in turn.items())
        steps = max(1, math.ceil(degrees / RISE_DEG_S * RATE_HZ))
        late = FOREARM_LATE if turn["shoulder_lift"] < 0 else 0.0  # minus = up
        frames = []
        for i in range(steps + 1):
            lead = i / steps
            rest = max(0.0, (lead - late) / (1 - late))
            frames.append({j: start[j] + d * (lead if j == "shoulder_lift" else rest) for j, d in turn.items()})
        return frames

    def _to_look(self) -> None:
        """Go to the viewing pose and make sure of it.

        Places are read off the picture as seen from exactly this pose. A joint
        that stops short under load is sent a little further until it is there.
        """
        self._play(self._rise(self.arm.positions()))
        aim, off = dict(self.look), {}
        for tries in range(5):
            time.sleep(self.settle_s)
            now = self.arm.positions()
            off = {j: self.arm.to_degrees(j, self.look[j] - now[j]) for j in JOINTS if j != "gripper"}
            worst = max(abs(v) for v in off.values())
            if worst <= LOOK_DEG or (tries == 4 and worst <= BACK_DEG):
                LOGGER.info("At the viewing pose within %.1f degrees after %d corrections", worst, tries)
                return
            if tries == 4:
                break
            if worst > 10.0:  # a servo that gave up under load needs a fresh start
                aim = dict(self.look)
                self._play(self._rise(now))
                continue
            for j, v in off.items():
                most = abs(self.arm.to_units(j, MAX_LEAN_DEG))
                aim[j] = min(self.look[j] + most, max(self.look[j] - most, aim[j] + self.arm.to_units(j, v)))
            self._play([aim, aim])
        LOGGER.warning("Not at the viewing pose, off by %s degrees", {j: round(v, 1) for j, v in off.items()})
        raise RobotError("手臂没能抬回看棋盘的位置，请检查供电，或者先停下看看有没有卡住。")

    def _play(self, frames: list[dict[str, float]], watch=None) -> None:
        if self.arm.stopped:
            raise RobotError("已经停下了。")
        self.teacher.play("下棋", 1.0, _skill={"rate_hz": RATE_HZ, "frames": frames, "watch": watch})

    def _look_for_board(self, note, first: bool = True) -> list[float]:
        """Look at the board; waits while the person slides it into place.

        The arm must look from its calibrated pose, so it is the paper that moves.
        `first`: a new sheet, whichever way round; later its cells keep their numbers.
        """
        self._to_look()
        until, told = time.monotonic() + PLACE_BOARD_S, ""
        while True:
            if first:
                self.seen_board = None
            try:
                seen = self._read()
                self._check_place()
                if not told:
                    return seen
                note("看到棋盘了，手先离开，纸别再动")
                time.sleep(HANDS_OFF_S)
                told = ""  # once more, without the hand
                continue
            except RobotError as exc:
                if self.arm.stopped or time.monotonic() > until:
                    raise
                if str(exc) != told:
                    told = str(exc)
                    note(f"{told}别动手臂，看着画面挪纸，我等你。")
            time.sleep(0.3)

    def _in_view(self, corners) -> bool:
        """Is this area of the sheet in the picture, and not behind the gripper?"""
        to_picture = np.linalg.inv(_homography(self.image, self.sheet.outline()))
        hidden = cv2.convexHull(np.float32(GRIPPER))
        spots = [(u, v) for u in np.linspace(0, 1, 13) for v in np.linspace(0, 1, 13)]
        seen = _through(to_picture, _through(_homography(UNIT, np.asarray(corners).tolist()), spots))
        return bool(np.all((seen > 0.0) & (seen < 1.0))) and all(
            cv2.pointPolygonTest(hidden, (float(x), float(y)), False) < 0 for x, y in seen
        )

    def _in_reach(self, corners) -> bool:
        try:
            self._plan(self.sheet, np.asarray(corners).tolist(), GRID[:4])
            return True
        except RobotError:
            return False

    def _seen_spots(self) -> list[list[float]]:
        """Places on the sheet from the middle of the picture outward."""
        shares = [(u, v) for u in np.linspace(0.15, 0.85, 15) for v in np.linspace(0.1, 0.8, 15)]
        shares.sort(key=lambda p: math.hypot(p[0] - 0.5, (p[1] - 0.33) * 0.6))
        return _through(_homography(self.image, self.sheet.outline()), shares).tolist()

    def _check_place(self) -> None:
        """Every cell in view and within reach? Else say which way to slide the paper, and how far."""
        sheet = self.sheet
        board = np.array(self._board_on_sheet(sheet))
        middle = board.mean(axis=0)
        step = sheet._ground(*middle)
        slope = np.stack([sheet._ground(*(middle + d)) - step for d in ((1, 0), (0, 1))], axis=1)
        out = np.linalg.solve(slope, step)
        out /= np.linalg.norm(out)  # on the sheet, straight away from the arm
        in_view, in_reach = self._in_view, self._in_reach
        if not in_view(board):
            for far in range(10, 80, 5):
                if in_view(board + out * far):
                    raise RobotError(f"棋盘被夹爪挡住了一点，往远离机械臂的方向挪大约 {math.ceil(far / 10)} 厘米。")
            raise RobotError("棋盘被夹爪挡住了，往远离机械臂的方向挪一点。")
        if not in_reach(board):
            for near in range(5, 80, 5):
                if in_reach(board - out * near):
                    raise RobotError(f"最远的格子够不到，往机械臂这边挪大约 {math.ceil(near / 10)} 厘米。")
            raise RobotError("有的格子够不到，把棋盘挪到画面正中间一点。")

    def _read(self) -> list[float]:
        sheet = self.sheet
        to_sheet = _homography(self.image, sheet.outline())
        shots = []
        for _ in range(8):
            jpeg = self.frame()
            corners = find_board(jpeg, to_sheet)
            if corners is not None:
                self.seen_board = same_order(corners, self.seen_board) if self.seen_board else corners
                shots.append(ink(jpeg, self.seen_board))
                if len(shots) == 3:
                    break
            time.sleep(self.settle_s / 4)
        if not shots:
            raise RobotError("没找到棋盘。棋盘要有外框、完整露出来，手别挡着。")
        return [float(np.median(cell)) for cell in zip(*shots)]

    def _photo(self) -> np.ndarray:
        return np.mean([_grey(self.frame()) for _ in range(3)], axis=0).astype(np.uint8)

    def _learn(self, before: np.ndarray, wanted) -> float | None:
        """Compare the new mark with its place and aim the next one better.

        Returns the miss in mm, or None when no new mark can be seen.
        """
        time.sleep(self.settle_s)
        sheet = self.sheet
        seen = find_new_mark(before, self._photo(), _homography(self.image, sheet.outline()), wanted)
        if seen is None:
            return None
        out, left = sheet.miss(wanted, seen)
        size = math.hypot(out, left)
        if size > MISS_MM:
            shift = [self.shift[0] - out, self.shift[1] - left]
            if math.hypot(*shift) > MAX_SHIFT_MM:
                raise RobotError("笔移位太多了，请固定好笔，重新标四个角。")
            self.shift = shift
            sheet.shift = tuple(shift)
            self._save()
        LOGGER.info("Mark landed %.1f mm outward, %.1f mm left of its place; shift now %s", out, left, np.round(self.shift, 1))
        return size

    def _free_spot(self, picture: np.ndarray) -> list[float] | None:
        """Blank paper for a test cross: the middle, or a place not nearer the gripper."""
        sheet = self.sheet
        x, y = sheet.width / 2, sheet.height / 2
        third = OWN_BOARD_MM / 3
        spots = [[x + i * third, y + j * third] for i, j in ((0, 0), (-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))]
        near = sheet._reach(spots[0]) - 0.01
        spots = [s for s in spots if sheet._reach(s) >= near] + self._seen_spots()
        lines = _lines_on_sheet(_thin_lines(picture), _homography(self.image, sheet.outline()))
        for spot in spots:
            around = _square(spot, 30.0)  # the viewing pose may not show the whole sheet
            if (np.abs(lines - spot).max(axis=1) < 15.0).sum() < 20 and self._in_view(around) and self._in_reach(around):
                return spot
        return None

    def _board_on_sheet(self, sheet: Sheet) -> list[list[float]]:
        return _through(_homography(self.image, sheet.outline()), self.seen_board).tolist()

    def draw(self, lines, extra_mm: float = 0.0, board=None) -> None:
        """Plan the whole path first, so an unreachable point moves nothing."""
        sheet = self.sheet
        frames = self._plan(sheet, board or self._board_on_sheet(sheet), lines, extra_mm)
        if self.arm.grip_goal is None and not self.arm.grip()["held"]:
            raise RobotError("夹爪里没有笔，请先放好笔。")
        self._to_look()
        time.sleep(self.settle_s)
        trace: list[tuple[np.ndarray, np.ndarray]] = []  # pen tip (commanded, real), mm

        def watch(command, real) -> None:
            sent, got = (sheet.geometry.tip(p)[:3] * 1000.0 for p in (command, real))
            level = np.array([0.0, 0.0, sheet.height_at(float(np.hypot(*sent[:2])) - self.shift[0])])
            trace.append((sent - level, got - level))

        # In one go: a new motion starts from where the sagging arm really is, lower.
        self._play(frames + self._rise(frames[-1]), watch)
        self._to_look()
        self.pressed = pressed_mm(trace) if len(lines) == 1 else None

    def _change_height(self, delta_mm: float, spot) -> float:
        """Move the pen up (+) or down at this distance from the arm, and little elsewhere.

        One height for all failed: raised for the far row, the pen no longer
        reached the paper in the near one. Returns the change at the spot.
        """
        reach = self.sheet._reach(spot) * 1000.0
        before = self.trim_mm + self.sheet.height_at(reach)
        at = reach - self.sheet.middle
        share = np.array([np.interp(at, TILT_AT_MM, unit) for unit in np.eye(3)])
        tilt = np.array(self.tilt) + delta_mm * share / float(share @ share)
        self.trim_mm = round(min(MAX_TRIM_MM, max(MIN_TRIM_MM, self.trim_mm + float(tilt[1]))), 1)
        self.tilt = [round(float(v), 1) for v in np.clip(tilt - tilt[1], -MAX_TILT_MM, MAX_TILT_MM)]
        self.sheet.tilt = tuple(self.tilt)
        self._save()
        change = self.trim_mm + self.sheet.height_at(reach) - before
        LOGGER.info("Pen %.1f mm higher at reach %.0f; height %.1f, tilt %s", change, reach, self.trim_mm, self.tilt)
        return change

    def _ease_off(self, spot) -> float:
        """Raise the pen if the paper pushed the arm up; never lowers it."""
        if self.pressed is None or self.pressed <= PRESS_MM + 1.0:
            return 0.0
        return self._change_height(min(6.0, self.pressed - PRESS_MM), spot)

    def _plan(self, sheet: Sheet, board, lines, extra_mm: float = 0.0) -> list[dict[str, float]]:
        frames = sheet.strokes(board, lines, self.trim_mm + extra_mm)
        for frame in frames:
            for joint in JOINTS:
                if joint != "gripper" and abs(self.arm.clamp_position(joint, frame[joint]) - frame[joint]) > 0.5:
                    raise RobotError("这个位置笔够不到，请把棋盘挪近一点。")
        return frames

    def _own_board(self) -> list[list[float]]:
        """Where the arm draws a board itself: as large as can be seen and reached."""
        middle = [self.sheet.width / 2, self.sheet.height / 2]
        for side in np.arange(OWN_BOARD_MM, BOARD_MM[0] - 1, -5.0):
            for spot in [middle, *self._seen_spots()]:
                board = _square(spot, float(side))
                if self._in_view(board) and self._in_reach(board):
                    return board
        raise RobotError("从看棋盘的姿势看，放不下一个棋盘。")

    def _require_ready(self) -> None:
        missing = self.missing()
        if missing:
            raise RobotError(f"{missing}，请先打开井字棋页面设置。")
        if self.arm.guiding:
            raise RobotError("手臂还是放松的，请先点“扶好了，锁住”。")

    # Steps, each run in the background with `note` showing progress

    def _apart(self, a: dict[str, float], b: dict[str, float]) -> float:
        return max(abs(self.arm.to_degrees(j, a[j] - b[j])) for j in JOINTS if j != "gripper")

    def _corners_in_view(self, to_sheets) -> list[list[float]]:
        shots = []
        for _ in range(8):
            jpeg = self.frame()
            shots += [c for c in (find_board(jpeg, m) for m in to_sheets) if c is not None][:1]
            if len(shots) == 5:
                break
            time.sleep(self.settle_s / 4)
        if len(shots) < 3:
            raise RobotError("没找到棋盘。棋盘要有外框、完整露出来，手别挡着。")
        return np.median([same_order(c, shots[0]) for c in shots], axis=0).tolist()

    def relook(self, note) -> str:
        """Make the pose the arm is in the viewing pose, without calibrating again.

        The same board is looked at from the new pose, the old one, and the new one
        again; the old view says where it lies, which tells what the new view shows.
        """
        self._require_ready()
        self.playing = False
        now = self.arm.positions()
        if self.next_look is None or min(self._apart(now, self.next_look), self._apart(now, self.look)) > NEW_POSE_DEG:
            self.next_look = {**now, "gripper": self.look["gripper"]}
            self._save()
        old, new = self.look, self.next_look
        if self._apart(old, new) < LOOK_DEG:
            self.next_look = None
            self._save()
            return "现在就是看棋盘的姿势，不用换。"
        note("我用新旧两个姿势各看一次棋盘，手离开，纸别动")
        time.sleep(HANDS_OFF_S)
        rough = [np.diag([w, w * 0.6, 1.0]) for w in VIEW_MM]
        outline = self.sheet.outline()

        def view(pose, to_sheets, name: str) -> list[list[float]]:
            self.look = pose
            self._to_look()
            time.sleep(self.settle_s)
            try:
                return self._corners_in_view(to_sheets)
            except RobotError as exc:
                raise RobotError(f"从{name}姿势看，{exc}挪一下纸再来一次，新姿势我记着。") from exc

        try:
            first = view(new, rough, "新")
            seen = view(old, [_homography(self.image, outline)], "旧")
            last = same_order(view(new, rough, "新"), first)
        finally:
            self.look = old
        table = _through(_homography(self.image, outline), _like(seen, first)).tolist()
        to_sheet = _homography(last, table)
        moved = float(np.linalg.norm(_through(to_sheet, first) - table, axis=1).max())
        LOGGER.info("New viewing pose: board at %s mm, repeated within %.1f mm", np.round(table).tolist(), moved)
        if moved > PAPER_MOVED_MM:
            raise RobotError("看的时候纸动了，把纸贴住再来一次，新姿势我记着。")
        self.look, self.next_look = new, None
        self.image = _through(np.linalg.inv(to_sheet), outline).tolist()  # may reach past the picture
        self.seen_board = last
        self._save()
        try:
            self._check_place()
        except RobotError as exc:
            return f"新的预备姿势记住了。{exc}"
        return "新的预备姿势记住了，棋盘放在现在这个位置就行。"

    def rehearse(self, note) -> str:
        """The test cross, 2 cm above the paper."""
        self._require_ready()
        note("我在纸上方空走一遍，手先离开")
        time.sleep(HANDS_OFF_S)
        self.draw(cross(4), 20.0, self._own_board())
        return "走完了。位置大致在纸中间就可以试画。"

    def test_cross(self, note) -> str:
        """A cross on blank paper; where it lands corrects the aim."""
        self._require_ready()
        note("我试画一个叉，手先离开")
        time.sleep(HANDS_OFF_S)
        self._to_look()
        time.sleep(self.settle_s)
        before = self._photo()
        spot = self._free_spot(before)
        if spot is None:
            return "纸上没有空地方了，换一张白纸再试画。"
        self.draw(cross(4), board=_square(spot, OWN_BOARD_MM))
        raised = self._ease_off(spot)
        miss = self._learn(before, spot)
        if raised and (miss is None or miss <= MISS_MM):
            return f"笔压得太重，我抬高了 {raised:.0f} 毫米，再试画一个。"
        if miss is None:
            return "我没看到画出来的叉。没碰到纸就点“低一点”，再试画。"
        if miss > MISS_MM:
            return f"落点偏了 {miss:.0f} 毫米，我已经自己改过来了，再试画一个确认。"
        return "落点准了。线太淡就点“低一点”，压得太重就点“高一点”。"

    def draw_grid(self, note) -> str:
        self._require_ready()
        note("我来画棋盘，手先离开")
        time.sleep(HANDS_OFF_S)
        self.draw(GRID, board=self._own_board())
        return "棋盘画好了。"

    def start(self, me_first: bool, note) -> str:
        self._require_ready()
        self.playing = False
        self.board = [""] * 9
        note("我先看看棋盘，手先离开")
        time.sleep(HANDS_OFF_S)
        self.seen_board = None  # a new sheet, wherever it lies
        self.paper = self._look_for_board(note)
        there = [i for i, ink_seen in enumerate(self.paper) if ink_seen > FIRST_INK]
        LOGGER.info("Ink in the cells of the new board: %s", np.round(self.paper, 3).tolist())
        if there and me_first:
            return f"你让我先下，可是我在第 {there[0] // 3 + 1} 行第 {there[0] % 3 + 1} 列看到有记号。换一张空棋盘，或者说“我先下，画好了”。"
        if len(there) > 1:
            return "棋盘上已经有好几个记号了，请换一张空棋盘，再说“下井字棋”。"
        self.playing = True
        if there:  # the person did not wait for us to look at the empty board
            self.board[there[0]] = "O"
            note("看到你先画了一个圈")
            return self._my_turn(note)
        if me_first:
            return self._my_turn(note)
        return "你先下，画圈。画好把手拿开，说“我下好了”。"

    def human_moved(self, note) -> str:
        self._require_ready()
        if not self.playing:
            return self.start(False, note)  # they drew first and only then spoke up
        note("我看看你下在哪")
        seen = self._look_for_board(note, first=False)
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
        self._read()  # where the board lies now, after the hand has gone
        for again in (False, True):
            before = self._photo()
            was = np.array(self._board_on_sheet(self.sheet))
            place = _homography(UNIT, was.tolist())
            wanted = _through(place, [centre(cell)])[0].tolist()
            cell_mm = math.dist(*_through(place, [centre(0), centre(1)]))
            try:
                self.draw(cross(cell))
            except Exception:
                self.playing = False  # half a cross on the paper: this board is spoiled
                raise
            self.board[cell] = "X"
            raised = self._ease_off(wanted)
            try:
                seen = self._read()
            except RobotError:
                if self.arm.stopped:
                    raise
                return self._result() or "我下好了，可是现在看不全棋盘。你接着画，画好说“我下好了”，我再找一遍。"
            moved = float(np.linalg.norm(np.array(self._board_on_sheet(self.sheet)) - was, axis=1).mean())
            added = seen[cell] - self.paper[cell]
            drawn = added > CROSS_INK
            LOGGER.info("Cross in cell %d: ink %.3f; the board moved %.1f mm", cell, added, moved)
            if moved <= PAPER_MOVED_MM and not again:  # else it says nothing about the pen
                try:
                    miss = self._learn(before, wanted)
                except RobotError:
                    self.playing = False
                    raise
                if miss is not None and miss > cell_mm / 2:
                    self.playing = False
                    return f"我的叉画偏了 {miss:.0f} 毫米，已经自己改过来了。换一张空棋盘，我们重新来。"
            if drawn or again:
                break
            if not raised:
                self._change_height(-LOWER_MM, wanted)
            note("这一笔没画清楚，我再描一遍，手先别过来")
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
