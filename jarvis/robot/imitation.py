"""Retarget a watched hand motion onto the arm ("watch me, then imitate").

The perception side watches the operator's hand with the parked, motionless
wrist camera and sends a short series of planar samples relative to where the
hand started:

    dx    horizontal offset, image widths, + = toward image right (mirrored view)
    dy    vertical offset, image heights, + = down
    droll in-plane hand rotation, degrees, + = clockwise in the image

They are mapped onto three joints around the current (viewing) pose, using
the same direction conventions that face and pointing tracking were verified
with on the real arm: + pan turns the camera toward image right, + wrist_flex
tilts it down. Monocular depth is ignored. Only the robot joint trajectory is
kept; the hand samples are discarded after retargeting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from .robot import JOINTS, RobotError
from .skills import smooth_frames, trim_idle

MIN_SAMPLES = 10
MAX_SAMPLES = 30 * 20  # 20 s at 30 Hz
# Big, casual demo waves often leave the frame for a moment; gaps are
# interpolated, so a lower coverage is still usable.
MIN_HAND_RATIO = 0.4


@dataclass(frozen=True)
class ImitationGains:
    pan_deg_per_width: float = 90.0
    flex_deg_per_height: float = 50.0
    # Wrist roll is off by default: a wave is pan only, and roll is noisy.
    roll_scale: float = 0.0
    max_pan_deg: float = 30.0
    max_flex_deg: float = 25.0
    max_roll_deg: float = 45.0
    # The weaker axis of a gesture is scaled by this: the up-down arc of the
    # fingertips in a side-to-side wave is a by-product of the elbow, not intent.
    minor_axis_scale: float = 0.2


@dataclass(frozen=True)
class HandSample:
    t: float
    dx: float
    dy: float
    droll: float


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _soft_limit(value: float, limit: float) -> float:
    """Saturate smoothly: small motions keep their gain, big ones approach
    the limit without flat-topping, so a large wave still looks like a wave."""
    if limit <= 0:
        return 0.0
    return limit * math.tanh(value / limit)


def resample(samples: Sequence[HandSample], rate_hz: float) -> list[HandSample]:
    """Linear resampling onto a fixed clock (input may have frame-rate jitter)."""
    ordered = sorted(samples, key=lambda s: s.t)
    if len(ordered) < 2:
        return list(ordered)
    start, end = ordered[0].t, ordered[-1].t
    count = max(2, int(round((end - start) * rate_hz)) + 1)
    result, index = [], 0
    for k in range(count):
        t = start + k / rate_hz
        while index < len(ordered) - 2 and ordered[index + 1].t < t:
            index += 1
        a, b = ordered[index], ordered[index + 1]
        span = max(b.t - a.t, 1e-9)
        w = min(1.0, max(0.0, (t - a.t) / span))
        result.append(
            HandSample(
                t=t,
                dx=a.dx + (b.dx - a.dx) * w,
                dy=a.dy + (b.dy - a.dy) * w,
                droll=a.droll + (b.droll - a.droll) * w,
            )
        )
    return result


ARM_SMOOTH_S = 0.1  # the body model's angles tremble by tens of degrees at close range
EVEN_DEG_PER_S = 70.0  # a little below what playback allows, so it never has to brake
MAX_STRETCH = 2.5


def steady(values: Sequence[float], rate_hz: float, sigma_s: float) -> list[float]:
    """Gaussian average without delay: trembling goes, a wave of the arm stays."""
    reach = int(math.ceil(3 * sigma_s * rate_hz))
    weights = [math.exp(-0.5 * (k / (sigma_s * rate_hz)) ** 2) for k in range(-reach, reach + 1)]
    out = []
    for i in range(len(values)):
        near = [(w, values[i + k]) for k, w in zip(range(-reach, reach + 1), weights) if 0 <= i + k < len(values)]
        out.append(sum(w * v for w, v in near) / sum(w for w, _ in near))
    return out


def even_pace(
    frames: list[dict[str, float]], to_units: Callable[[str, float], float], rate_hz: float
) -> list[dict[str, float]]:
    """Slow a fast motion down as a whole. Playback would brake inside every
    single swing instead, which looks like stopping and starting."""
    fastest = max(
        (abs(b[j] - a[j]) / max(abs(to_units(j, 1.0)), 1e-9) for a, b in zip(frames, frames[1:]) for j in a), default=0.0
    ) * rate_hz
    stretch = min(MAX_STRETCH, fastest / EVEN_DEG_PER_S)
    if stretch <= 1.0:
        return frames
    count = int(math.ceil((len(frames) - 1) * stretch)) + 1
    out = []
    for k in range(count):
        at = k * (len(frames) - 1) / (count - 1)
        i = min(int(at), len(frames) - 2)
        out.append({j: frames[i][j] + (frames[i + 1][j] - frames[i][j]) * (at - i) for j in frames[i]})
    return out


def retarget(
    samples: Sequence[HandSample],
    base_pose: dict[str, float],
    to_units: Callable[[str, float], float],
    clamp_position: Callable[[str, float], float],
    *,
    rate_hz: float = 30.0,
    gains: ImitationGains = ImitationGains(),
    center: bool = True,
) -> list[dict[str, float]]:
    if len(samples) < MIN_SAMPLES:
        raise RobotError("看到手的时间太短，没有学到动作。")
    if len(samples) > MAX_SAMPLES:
        raise RobotError("观察时间过长。")
    for s in samples:
        if not all(math.isfinite(v) for v in (s.t, s.dx, s.dy, s.droll)):
            raise RobotError("动作数据包含无效数值。")
    timeline = resample(samples, rate_hz)
    if center:
        # Oscillate around the viewing pose instead of the hand's first
        # position, so a wave that started at one edge is not one-sided.
        mx = sum(s.dx for s in timeline) / len(timeline)
        my = sum(s.dy for s in timeline) / len(timeline)
        mr = sum(s.droll for s in timeline) / len(timeline)
        timeline = [HandSample(s.t, s.dx - mx, s.dy - my, s.droll - mr) for s in timeline]
    # Keep the dominant direction of the gesture and damp the other one.
    x_span = max(s.dx for s in timeline) - min(s.dx for s in timeline)
    y_span = max(s.dy for s in timeline) - min(s.dy for s in timeline)
    kx, ky = (1.0, gains.minor_axis_scale) if x_span >= y_span else (gains.minor_axis_scale, 1.0)
    timeline = [HandSample(s.t, s.dx * kx, s.dy * ky, s.droll) for s in timeline]
    frames = []
    for s in timeline:
        offsets = {
            "shoulder_pan": _soft_limit(gains.pan_deg_per_width * s.dx, gains.max_pan_deg),
            "wrist_flex": _soft_limit(gains.flex_deg_per_height * s.dy, gains.max_flex_deg),
            "wrist_roll": _soft_limit(gains.roll_scale * s.droll, gains.max_roll_deg),
        }
        frame = {}
        for joint in JOINTS:
            value = base_pose[joint]
            if joint in offsets:
                value += to_units(joint, offsets[joint])
            frame[joint] = clamp_position(joint, value)
        frames.append(frame)
    frames = trim_idle(smooth_frames(frames))
    if len(frames) < 5:
        raise RobotError("几乎没有看到手在动，没有学到动作。")
    frames = even_pace(frames, to_units, rate_hz)
    # End where it started so a replay leaves the arm in the viewing pose.
    frames.append({joint: clamp_position(joint, base_pose[joint]) for joint in JOINTS})
    return frames


# --- Gripper imitation --------------------------------------------------------

JAW_CLOSED, JAW_OPEN = 6.0, 60.0  # gripper units; short of the stop, where the servo would stall


def retarget_grip(
    samples: Sequence[tuple[float, float]],
    base_pose: dict[str, float],
    clamp_position: Callable[[str, float], float],
    *,
    rate_hz: float = 30.0,
) -> list[dict[str, float]]:
    """(time, 0 closed .. 1 open) of the fingers -> the jaws do the same, nothing else moves."""
    if len(samples) < MIN_SAMPLES:
        raise RobotError("看到手指的时间太短，没有学到动作。")
    if len(samples) > MAX_SAMPLES:
        raise RobotError("观察时间过长。")
    if not all(math.isfinite(v) for sample in samples for v in sample):
        raise RobotError("动作数据包含无效数值。")
    base = {joint: clamp_position(joint, base_pose[joint]) for joint in JOINTS}
    timeline = resample([HandSample(t, opened, 0.0, 0.0) for t, opened in samples], rate_hz)
    frames = [
        {**base, "gripper": clamp_position("gripper", JAW_CLOSED + (JAW_OPEN - JAW_CLOSED) * min(1.0, max(0.0, s.dx)))}
        for s in timeline
    ]
    frames = trim_idle(smooth_frames(frames))
    if len(frames) < 5:
        raise RobotError("几乎没有看到手指在动，没有学到动作。")
    return [*frames, base]


# --- Arm imitation ----------------------------------------------------------
#
# A fixed camera (the laptop camera) watches the operator's arm. Perception
# measures three planar angles in the image, relative to where the arm started:
#
#   dshoulder  upper arm vs. the torso's downward direction
#   delbow     forearm vs. upper arm
#   dwrist     hand vs. forearm
#
# Each is in degrees, + = rotating the arm outward/upward (mirrored so the left
# and right arm read the same). SO101 joints 2, 3 and 4 bend in one vertical
# plane, so the three angles map one-to-one onto shoulder_lift, elbow_flex and
# wrist_flex around the current pose. The signs below were verified on the
# real arm with a single small step per joint.

MIN_ARM_RATIO = 0.5


@dataclass(frozen=True)
class ArmGains:
    # Verified on the real arm 2026-12-15 with 8° single-joint steps: + raises
    # shoulder_lift (upper arm up) but lowers elbow_flex and wrist_flex.
    shoulder_sign: float = 1.0
    elbow_sign: float = -1.0
    wrist_sign: float = -1.0
    scale: float = 1.0
    max_shoulder_deg: float = 35.0
    max_elbow_deg: float = 60.0
    max_wrist_deg: float = 35.0
    # Joints 2-4 bend in one vertical plane. Facing the operator, that plane
    # runs toward/away from them, so a person's side-to-side arm motion would
    # come out front-to-back. Turning the base this far first puts the plane
    # across the operator's view, like a mirror image of their arm.
    mirror_turn_deg: float = 90.0
    turn_seconds: float = 3.0
    # Keep the motion this far above the shoulder_lift lower stop: holding a
    # servo against its end stop draws stall current, and with several joints
    # moving at once that pulled servo 1 into an input-voltage fault.
    lift_stop_margin_deg: float = 4.0
    # While turned: hold the wrist straight (it reads as a forearm extension,
    # like a person's hand). The camera sits above the gripper now, clear of the
    # upper arm, so the gripper no longer has to roll aside.
    turned_roll_deg: float = 0.0
    follow_wrist: bool = False
    # Set on the real arm 2026-12-15 by eye (wrist in line with the forearm).
    wrist_flex_straight: float | None = 11.6  # robot units; None = keep the start value


@dataclass(frozen=True)
class ArmSample:
    t: float
    dshoulder: float
    delbow: float
    dwrist: float


ARM_JOINTS = (
    ("shoulder_lift", "dshoulder", "shoulder_sign", "max_shoulder_deg"),
    ("elbow_flex", "delbow", "elbow_sign", "max_elbow_deg"),
    ("wrist_flex", "dwrist", "wrist_sign", "max_wrist_deg"),
)


def resample_arm(samples: Sequence[ArmSample], rate_hz: float) -> list[ArmSample]:
    hand_like = [HandSample(s.t, s.dshoulder, s.delbow, s.dwrist) for s in samples]
    return [ArmSample(s.t, s.dx, s.dy, s.droll) for s in resample(hand_like, rate_hz)]


def retarget_arm(
    samples: Sequence[ArmSample],
    base_pose: dict[str, float],
    to_units: Callable[[str, float], float],
    clamp_position: Callable[[str, float], float],
    *,
    rate_hz: float = 30.0,
    gains: ArmGains = ArmGains(),
    turn_deg: float = 0.0,
) -> list[dict[str, float]]:
    if len(samples) < MIN_SAMPLES:
        raise RobotError("看到手臂的时间太短，没有学到动作。")
    if len(samples) > MAX_SAMPLES:
        raise RobotError("观察时间过长。")
    for s in samples:
        if not all(math.isfinite(v) for v in (s.t, s.dshoulder, s.delbow, s.dwrist)):
            raise RobotError("动作数据包含无效数值。")
    start = {joint: clamp_position(joint, base_pose[joint]) for joint in JOINTS}
    turned = dict(start)
    turned["shoulder_pan"] = clamp_position("shoulder_pan", base_pose["shoulder_pan"] + to_units("shoulder_pan", turn_deg))
    lift_floor = clamp_position("shoulder_lift", -1e9) + to_units("shoulder_lift", gains.lift_stop_margin_deg)
    turned["shoulder_lift"] = max(turned["shoulder_lift"], lift_floor)
    if turn_deg:
        turned["wrist_roll"] = clamp_position(
            "wrist_roll", base_pose["wrist_roll"] + to_units("wrist_roll", gains.turned_roll_deg)
        )
        if gains.wrist_flex_straight is not None:
            turned["wrist_flex"] = clamp_position("wrist_flex", gains.wrist_flex_straight)
    frames = []
    timeline = resample_arm(samples, rate_hz)
    tracks = [
        steady([getattr(s, field) for s in timeline], rate_hz, ARM_SMOOTH_S) for field in ("dshoulder", "delbow", "dwrist")
    ]
    for s in (ArmSample(s.t, *angles) for s, *angles in zip(timeline, *tracks)):
        offsets = {
            joint: _soft_limit(
                getattr(gains, sign) * gains.scale * getattr(s, field), getattr(gains, limit)
            )
            for joint, field, sign, limit in ARM_JOINTS
        }
        if not gains.follow_wrist:
            offsets["wrist_flex"] = 0.0
        frame = {}
        for joint in JOINTS:
            value = turned[joint]
            if joint in offsets:
                value += to_units(joint, offsets[joint])
            frame[joint] = clamp_position(joint, value)
        frame["shoulder_lift"] = max(frame["shoulder_lift"], lift_floor)
        frames.append(frame)
    frames = trim_idle(smooth_frames(frames))
    if len(frames) < 5:
        raise RobotError("几乎没有看到手臂在动，没有学到动作。")
    frames = even_pace(frames, to_units, rate_hz)
    if turn_deg or frames[0] != start:
        ramp = max(2, int(round(gains.turn_seconds * rate_hz)))
        frames = _ramp(start, frames[0], ramp) + frames + _ramp(frames[-1], start, ramp)[1:]
    frames.append(start)
    return frames


def _ramp(a: dict[str, float], b: dict[str, float], count: int) -> list[dict[str, float]]:
    """Eased (smoothstep) move from a to b, count frames including both ends."""
    out = []
    for k in range(count):
        u = k / (count - 1)
        w = u * u * (3 - 2 * u)
        out.append({j: a[j] + (b[j] - a[j]) * w for j in a})
    return out
