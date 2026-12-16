"""Follow the operator's pointing once, then stop (for "看看我指的地方").

Runs for a few seconds on the robot's wrist-camera frames, reusing the
midterm demo's pointing planner and its bounded /api/servo bridge. It stops
as soon as the pointing has settled, the hand is gone for a while, or the time
or step budget runs out, and prints one aggregate JSON line. No frames or
landmarks are kept.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


def main() -> int:
    import cv2
    import numpy as np

    from .pipeline import PerceptionPipeline
    from .servo import HttpPointingServoBridge, PointingGazeConfig, PointingGazePlanner

    parser = argparse.ArgumentParser(description="跟着手指看一次")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()

    planner = PointingGazePlanner(
        PointingGazeConfig(
            pan_gain_deg=16.0,
            vertical_gain_deg=10.0,
            max_step_deg=5.0,
            deadband=0.10,
            min_confidence=0.55,
        )
    )
    bridge = HttpPointingServoBridge(
        f"{args.server}/api/servo",
        rate_hz=3.0,
        vertical_rate_hz=2.0,
        max_step_deg=5.0,
        vertical_max_step_deg=4.0,
        max_steps_per_gesture=args.max_steps,
        settle_s=0.25,
        enable_vertical=True,
    )

    def fetch():
        try:
            with urllib.request.urlopen(f"{args.server}/api/frame?t={time.time_ns()}", timeout=2) as r:
                return cv2.imdecode(np.frombuffer(r.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            return None

    frames = seen = steps = 0
    last_seen = None
    reason = "timeout"
    with PerceptionPipeline(hand_confidence=0.35) as pipeline:
        started = time.monotonic()
        while (now := time.monotonic() - started) < args.seconds:
            image = fetch()
            if image is None:
                continue
            frames += 1
            result = pipeline.process(image, now)
            recommendation = planner.update(result)
            if result.pointing is not None:
                seen += 1
                last_seen = now
            sent = bridge.maybe_send(recommendation)
            if sent and sent.get("sent"):
                steps += 1
            if sent and sent.get("reason") == "control_latched":
                reason = "stopped"
                break
            if sent and sent.get("reason") == "gesture_step_limit":
                reason = "step_limit"
                break
            if steps and recommendation.tracking and not recommendation.move:
                reason = "centered"  # the pointed-at area is in the middle now
                break
            if last_seen is not None and now - last_seen > 1.5:
                reason = "hand_gone"
                break
    print(json.dumps({"frames": frames, "pointing_frames": seen, "steps": steps, "reason": reason}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
