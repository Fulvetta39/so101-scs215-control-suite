"""Measure which way the operator's finger points in the robot camera image.

Watches /api/frame for up to a couple of seconds with the hand model and prints
one JSON line: {"found": bool, "dx": .., "dy": .., "frames": n, "pointing": k},
where (dx, dy) is the average unit pointing direction in image coordinates
(+x = image right, +y = image down) and (x, y) the average fingertip position,
both as shares of the image width and height. Only this aggregate is printed; no frames
or landmarks are kept.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request


def main() -> int:
    import cv2
    import numpy as np

    from .pipeline import PerceptionPipeline

    parser = argparse.ArgumentParser(description="手指指向哪边")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()

    sx = sy = tip_x = tip_y = 0.0
    frames = pointing = 0
    # mirror=False: the pipeline flips frames by default (selfie view), which
    # would swap left and right here.
    with PerceptionPipeline(hand_confidence=0.35, mirror=False) as pipeline:
        started = time.monotonic()
        while (now := time.monotonic() - started) < args.seconds or (pointing == 0 and now < args.seconds * 2):
            try:
                with urllib.request.urlopen(f"{args.server}/api/frame?t={time.time_ns()}", timeout=2) as r:
                    image = cv2.imdecode(np.frombuffer(r.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                continue
            if image is None:
                continue
            frames += 1
            ray = pipeline.process(image, now).pointing
            if ray is None:
                continue
            u, v = ray.direction_uv
            norm = math.hypot(u, v)
            if norm < 1e-6:
                continue
            sx += u / norm
            sy += v / norm
            tip_x += ray.origin_uv[0]
            tip_y += ray.origin_uv[1]
            pointing += 1
            if pointing >= 8:
                break
    norm = math.hypot(sx, sy)
    found = pointing >= 2 and norm > 1e-6
    print(
        json.dumps(
            {
                "found": found,
                "dx": round(sx / norm, 3) if found else 0.0,
                "dy": round(sy / norm, 3) if found else 0.0,
                "x": round(tip_x / pointing, 3) if found else 0.5,
                "y": round(tip_y / pointing, 3) if found else 0.5,
                "frames": frames,
                "pointing": pointing,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
