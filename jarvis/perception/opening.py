"""Did the fingers open and close while the hand stayed where it was?

Three ways people show a gripper: index and middle finger apart and together
(scissors), thumb and index finger (pinch), or the whole hand (fist). All are
measured in palm lengths or degrees, so the distance to the camera does not matter.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from .types import UvPoint

MIN_SEEN = 0.4  # share of the frames with a hand in them
MAX_TRAVEL = 1.2  # palm lengths; further and the hand itself was moving (a wave, a raised arm)
# Span between closed and open that counts as a movement, for each way of showing it.
ENOUGH = {"scissors": 14.0, "pinch": 0.5, "fist": 0.5}


def hand_opening(landmarks: Sequence[UvPoint], aspect: float) -> dict[str, float] | None:
    """`aspect` is image width / height: landmark x and y are shares of each."""
    if len(landmarks) < 21:
        return None
    points = [(p.x * aspect, p.y) for p in landmarks]

    def far(a: int, b: int) -> float:
        return math.dist(points[a], points[b])

    palm = far(0, 9)
    if palm < 1e-6:
        return None

    def heading(a: int, b: int) -> float:
        return math.atan2(points[b][1] - points[a][1], points[b][0] - points[a][0])

    apart = math.degrees(abs(math.remainder(heading(5, 8) - heading(9, 12), 2 * math.pi)))
    straight = min(far(5, 8), far(9, 12)) > 0.55 * palm  # a curled finger has no direction
    return {
        "scissors": apart if straight else math.nan,
        "pinch": far(4, 8) / palm,
        "fist": sum(far(tip, 0) for tip in (8, 12, 16, 20)) / 4 / palm,
        "x": sum(points[k][0] for k in (0, 5, 9, 17)) / 4,
        "y": sum(points[k][1] for k in (0, 5, 9, 17)) / 4,
        "palm": palm,
    }


def _ends(values: Sequence[float]) -> tuple[float, float]:
    """Lowest and highest, without the odd wild frame."""
    ordered = sorted(values)
    cut = len(ordered) // 12
    return ordered[cut], ordered[-1 - cut]


def grip_samples(observations, frames: int) -> tuple[list[dict], dict]:
    """([{"t", "open" 0..1}], summary); no samples if it was some other movement."""
    if len(observations) < max(10, MIN_SEEN * frames):
        return [], {}
    palm = median(o["palm"] for _, o in observations)
    travel = max(high - low for low, high in (_ends([o[axis] for _, o in observations]) for axis in ("x", "y"))) / palm
    tracks = {}
    for way, enough in ENOUGH.items():
        track = [(t, o[way]) for t, o in observations if math.isfinite(o[way])]
        if len(track) >= max(10, 0.7 * len(observations)):
            low, high = _ends([v for _, v in track])
            tracks[way] = ((high - low) / enough, low, high, track)
    summary = {"travel": round(travel, 2), **{way: round(found[0], 2) for way, found in tracks.items()}}
    if not tracks or travel > MAX_TRAVEL:
        return [], summary
    strength, low, high, track = max(tracks.values(), key=lambda found: found[0])
    if strength < 1.0:
        return [], summary
    start = track[0][0]
    values = [v for _, v in track]
    calm = [median(values[max(0, k - 1) : k + 2]) for k in range(len(values))]
    return [
        {"t": round(t - start, 4), "open": round(min(1.0, max(0.0, (v - low) / (high - low))), 3)}
        for (t, _), v in zip(track, calm)
    ], summary
