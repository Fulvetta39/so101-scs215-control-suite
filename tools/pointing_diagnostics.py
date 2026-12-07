"""Aggregate-only pointing diagnostics.

Pulls frames from the running robot service, runs the same hand detector as
the demo, and prints counts of why pointing was rejected. No frames,
landmarks or per-frame records are stored or printed.

Usage (robot service must be running; motion is not commanded):
    $env:PYTHONPATH = "."
    .venv_perception\\Scripts\\python.exe tools\\pointing_diagnostics.py --seconds 60
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter

import cv2
import numpy as np

from jarvis.perception.geometry import pointing_rejection_reason
from jarvis.perception.pipeline import PerceptionPipeline


def fetch_frame(url: str) -> np.ndarray | None:
    with urllib.request.urlopen(url, timeout=2) as response:
        data = np.frombuffer(response.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="http://127.0.0.1:8000/api/frame")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--hand-confidence", type=float, default=0.35)
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    confidences: list[float] = []
    frame_size = None
    started = time.monotonic()
    with PerceptionPipeline(face_confidence=0.6, hand_confidence=args.hand_confidence) as pipeline:
        while time.monotonic() - started < args.seconds:
            frame = fetch_frame(args.source)
            if frame is None:
                counts["frame_error"] += 1
                continue
            frame_size = frame.shape[1::-1]
            result = pipeline.process(frame, time.monotonic() - started)
            counts["frames"] += 1
            if result.faces:
                counts["face"] += 1
            if not result.hands:
                counts["no_hand"] += 1
                continue
            counts["hand"] += 1
            best = max(result.hands, key=lambda hand: hand.pointing_score)
            confidences.append(best.confidence)
            reason = pointing_rejection_reason(best.landmarks_uv)
            counts["pointing" if reason is None else f"reject:{reason}"] += 1
            if result.pointing is not None:
                counts["tracked_pointing"] += 1
    summary = {
        "frame_size": frame_size,
        "fps": round(counts["frames"] / args.seconds, 1),
        "counts": dict(counts),
        "mean_hand_confidence": round(float(np.mean(confidences)), 3) if confidences else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
