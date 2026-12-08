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
    # End where it started so a replay leaves the arm in the viewing pose.
    frames.append({joint: clamp_position(joint, base_pose[joint]) for joint in JOINTS})
    return frames
