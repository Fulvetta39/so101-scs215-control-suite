"""Watch the operator's hand and teach the arm the motion ("watch me, then imitate").

The arm must be parked and still (tracking stopped): the wrist camera is the
only camera and moves with the arm. Frames come from the robot service, hand
landmarks are reduced in memory to planar offsets relative to the start
(dx, dy, droll), and only those offsets are sent to the robot service, which
retargets them to joint motion and saves a named skill. Nothing is written to
disk here and no frames or landmarks are kept.

Usage:
    .venv_perception\\Scripts\\python.exe -m jarvis.perception.imitate --name 挥手
    ... --dry-run   # watch and summarise only, nothing is saved
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from typing import Sequence

from .geometry import MIDDLE_MCP, WRIST
from .types import UvPoint


def hand_pose(landmarks: Sequence[UvPoint]) -> tuple[float, float, float] | None:
    """Palm centre (u, v) and in-plane roll in degrees (0 = fingers up, + clockwise)."""
    if len(landmarks) < 21:
        return None
    cx = sum(p.x for p in landmarks) / len(landmarks)
    cy = sum(p.y for p in landmarks) / len(landmarks)
    vx = landmarks[MIDDLE_MCP].x - landmarks[WRIST].x
    vy = landmarks[MIDDLE_MCP].y - landmarks[WRIST].y
    if abs(vx) < 1e-9 and abs(vy) < 1e-9:
        return None
    roll = math.degrees(math.atan2(vx, -vy))
    return cx, cy, roll


MAX_HAND_SPEED = 4.0  # image widths/heights per second; faster = detection swap


def is_jump(observations, t: float, pose: tuple[float, float, float]) -> bool:
    """True if the hand moved implausibly fast since the last kept sample
    (usually the detector switching to another hand or a false positive)."""
    if not observations:
        return False
    last_t, (x, y, _) = observations[-1]
    dt = max(t - last_t, 1.0 / 30.0)
    return math.hypot(pose[0] - x, pose[1] - y) / dt > MAX_HAND_SPEED


def wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def relative_samples(observations: Sequence[tuple[float, tuple[float, float, float]]]) -> list[dict]:
    """Offsets from the first observation, with roll unwrapped across ±180°."""
    if not observations:
        return []
    t0, (x0, y0, r0) = observations[0]
    samples, previous_roll, unwrapped = [], r0, 0.0
    for t, (x, y, roll) in observations:
        unwrapped += wrap_degrees(roll - previous_roll)
        previous_roll = roll
        samples.append(
            {
                "t": round(t - t0, 4),
                "dx": round(x - x0, 5),
                "dy": round(y - y0, 5),
                "droll": round(max(-180.0, min(180.0, unwrapped)), 3),
            }
        )
    return samples


def summarize(samples: Sequence[dict], frames: int, hand_ratio: float) -> dict:
    def span(key: str) -> float:
        values = [s[key] for s in samples] or [0.0]
        return max(values) - min(values)

    return {
        "frames": frames,
        "hand_ratio": round(hand_ratio, 2),
        "dx_range": round(span("dx"), 3),
        "dy_range": round(span("dy"), 3),
        "roll_range_deg": round(span("droll"), 1),
    }


def main() -> int:
    import cv2
    import numpy as np

    from .pipeline import PerceptionPipeline

    parser = argparse.ArgumentParser(description="看示范学动作：观察手部动作并保存为技能")
    parser.add_argument("--name", required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--hand-confidence", type=float, default=0.35)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    status = json.load(urllib.request.urlopen(f"{args.server}/api/status", timeout=3))
    if status["robot"].get("smooth_tracking"):
        raise SystemExit("跟踪还在运行，摄像头会动。请先停止跟踪再示范。")

    def fetch():
        with urllib.request.urlopen(f"{args.server}/api/frame?t={time.time_ns()}", timeout=2) as r:
            return cv2.imdecode(np.frombuffer(r.read(), dtype=np.uint8), cv2.IMREAD_COLOR)

    for remaining in range(args.countdown, 0, -1):
        print(f"{remaining}…", flush=True)
        time.sleep(1.0)
    print("开始示范", flush=True)

    observations, frames = [], 0
    with PerceptionPipeline(hand_confidence=args.hand_confidence) as pipeline:
        started = time.monotonic()
        while (now := time.monotonic() - started) < args.seconds:
            frame = fetch()
            if frame is None:
                continue
            frames += 1
            result = pipeline.process(frame, now)
            if not result.hands:
                continue
            hand = max(result.hands, key=lambda h: h.confidence)
            pose = hand_pose(hand.landmarks_uv)
            if pose is not None and not is_jump(observations, now, pose):
                observations.append((now, pose))
    print("示范结束", flush=True)

    hand_ratio = len(observations) / max(1, frames)
    samples = relative_samples(observations)
    print(json.dumps(summarize(samples, frames, hand_ratio), ensure_ascii=False))
    if args.dry_run:
        return 0
    body = json.dumps({"name": args.name, "hand_ratio": hand_ratio, "samples": samples}).encode()
    request = urllib.request.Request(
        f"{args.server}/api/skills/imitate", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            print(json.loads(response.read())["message"])
    except urllib.error.HTTPError as exc:
        print("保存失败：", json.loads(exc.read()).get("detail"))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
