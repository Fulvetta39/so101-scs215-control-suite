"""Moving the gripper by centimetres ("往上抬 20 厘米，再往后 20 厘米")."""

from __future__ import annotations

import math

import numpy as np

from .robot import RobotError
from .tictactoe import PLANAR, TOOL, Geometry

STEP_M = 0.01
SPEED_M_S = 0.12
RATE_HZ = 30.0
FLOOR_M = 0.015  # the gripper tip stays this far above the desk
WRIST_FLOOR_M = 0.05
NEAREST_M = 0.08  # from the base's axis
MAX_CM = 40.0
TILTS = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90)  # how far the gripper may tilt on the way


def plan_shift(start: dict[str, float], up_cm: float, forward_cm: float, left_cm: float, to_degrees, limits):
    """Frames that carry the gripper along, and the (up, forward, left) cm really reached.

    Forward is away from the base, left is as seen from the arm. It goes up
    before it goes sideways and down after, keeps the gripper's tilt if it can,
    and stops early where the arm cannot reach.
    """
    wish = [float(v) for v in (up_cm, forward_cm, left_cm)]
    if not all(math.isfinite(v) for v in wish):
        raise RobotError("移动距离不对。")
    up, forward, left = (max(-MAX_CM, min(MAX_CM, v)) / 100.0 for v in wish)
    if max(abs(up), abs(forward), abs(left)) < 0.002:
        raise RobotError("没听明白要移动多远，可以说“往上抬 10 厘米”。")
    arm = Geometry(to_degrees)
    wrist = Geometry(to_degrees, (0.0, 0.0, 0.0, -TOOL[0], 0.0))
    tip = arm.tip(start)
    out = tip[:2] / np.linalg.norm(tip[:2])
    side = np.array([*(forward * out + left * np.array([-out[1], out[0]])), 0.0])
    lift = np.array([0.0, 0.0, up])
    legs = [lift, side] if up > 0 else [side, lift]
    floor, wrist_floor = min(FLOOR_M, tip[2]), min(WRIST_FLOOR_M, wrist.tip(start)[2])
    nearest = min(NEAREST_M, float(np.linalg.norm(tip[:2])))

    def follow(legs, tilt: float):
        """Poses every centimetre, until the first one out of reach."""
        points, at = [], np.zeros(3)
        for leg in legs:
            count = math.ceil(np.linalg.norm(leg) / STEP_M)
            points += [at + leg * (i + 1) / count for i in range(count)]
            at = at + leg
        poses = [dict(start)]
        for k, offset in enumerate(points):
            target = np.array([*(tip[:3] + offset), tip[3] + math.radians(tilt) * (k + 1) / len(points)])
            try:
                pose = arm.solve(target, poses[-1])
            except (RobotError, np.linalg.LinAlgError):
                break
            moved = ("shoulder_pan", *PLANAR)
            if any(not limits[j][0] <= pose[j] <= limits[j][1] and abs(pose[j]) > abs(start[j]) for j in moved):
                break
            if max(abs(pose[j] - poses[-1][j]) for j in moved) > 20.0:
                break
            if target[2] < floor - 1e-6 or wrist.tip(pose)[2] < wrist_floor - 1e-6 or np.linalg.norm(target[:2]) < nearest - 1e-6:
                break
            poses.append(pose)
        return poses, ([np.zeros(3)] + points)[len(poses) - 1], len(poses) > len(points)

    best = None
    for path in (legs, [lift + side]):
        for tilt in TILTS:
            poses, reached, complete = follow(path, tilt)
            left_over = float(np.linalg.norm(lift + side - reached))
            if best is None or left_over < best[2] - 1e-6:
                best = (poses, reached, left_over)
            if complete:
                break
        if best[2] < 1e-6:
            break
    poses, reached, _ = best
    if len(poses) < 3 and best[2] > 0.005:
        raise RobotError("这个方向已经到头了，再过去就够不着了。")

    path_m = STEP_M * (len(poses) - 1)
    steps = max(2, math.ceil(max(0.5, path_m / SPEED_M_S * 1.5) * RATE_HZ))
    frames = [dict(start)]
    for i in range(1, steps + 1):
        s = i / steps
        at = s * s * (3 - 2 * s) * (len(poses) - 1)
        k = min(int(at), len(poses) - 2)
        frames.append({j: poses[k][j] + (poses[k + 1][j] - poses[k][j]) * (at - k) for j in start})
    flat = reached[:2]
    return frames, (reached[2] * 100, float(flat @ out) * 100, float(flat @ np.array([-out[1], out[0]])) * 100)


def describe(reached, wanted) -> str:
    """"往上 20 厘米，往后 12 厘米，再远就够不着了。\""""
    words = (("往上", "往下"), ("往前", "往后"), ("往左", "往右"))
    parts = [f"{names[value < 0]} {abs(value):.0f} 厘米" for names, value in zip(words, reached) if abs(value) >= 0.5]
    short = any(abs(a - b) > 1.0 for a, b in zip(reached, wanted))
    return "好，" + "，".join(parts) + ("，再远就够不着了。" if short else "。")
