"""Watch the operator's arm and teach the SO101 the motion.

By default the robot's own wrist camera watches (frames from the robot
service); the arm is parked and still while recording, so the view is fixed.
Stand back far enough that the head, both shoulders and the moving arm are in
the picture, face the robot, and move one arm in the plane beside the body.
`--camera N` uses a local camera instead.
MediaPipe Pose gives shoulder, elbow, wrist and hand points; they are reduced
in memory to three joint angles relative to the start (see
jarvis/robot/imitation.py, "Arm imitation"), and only those angles are sent to
the robot service. No frames or landmarks are stored.

Usage:
    .venv_perception\\Scripts\\python.exe -m jarvis.perception.arm_imitate --name 抬手 --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

# MediaPipe Pose landmark indices.
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20

SIDES = {
    "right": (R_SHOULDER, R_ELBOW, R_WRIST, R_PINKY, R_INDEX, L_SHOULDER, 1.0),
    "left": (L_SHOULDER, L_ELBOW, L_WRIST, L_PINKY, L_INDEX, R_SHOULDER, -1.0),
}
MIN_VISIBILITY = 0.5
MAX_ANGLE_STEP_DEG = 60.0  # per frame; more is a detection glitch
MAX_REJECTED_IN_ROW = 2

Point = tuple[float, float]


def signed_angle(a: Point, b: Point) -> float:
    """Angle from vector a to vector b in image coordinates (y down), degrees."""
    cross = a[0] * b[1] - a[1] * b[0]
    dot = a[0] * b[0] + a[1] * b[1]
    return math.degrees(math.atan2(cross, dot))


def _vec(p: Point, q: Point) -> Point:
    return (q[0] - p[0], q[1] - p[1])


def arm_angles(points: Sequence[Point], visibility: Sequence[float], side: str) -> tuple[float, float, float] | None:
    """(shoulder, elbow, wrist) angles for one arm, mirrored to a common sign.

    points are in pixels (so the image aspect ratio does not skew angles).
    The torso's downward direction is taken perpendicular to the shoulder
    line, so the hips do not need to be in the picture.
    """
    shoulder, elbow, wrist, pinky, index, other_shoulder, mirror = SIDES[side]
    needed = (shoulder, elbow, wrist, other_shoulder)
    if len(points) <= max(SIDES["right"][:6]) or any(visibility[i] < MIN_VISIBILITY for i in needed):
        return None
    across = _vec(points[shoulder], points[other_shoulder])
    if side == "left":
        across = (-across[0], -across[1])
    down = (-across[1], across[0])
    upper = _vec(points[shoulder], points[elbow])
    fore = _vec(points[elbow], points[wrist])
    hand_tip = ((points[pinky][0] + points[index][0]) / 2, (points[pinky][1] + points[index][1]) / 2)
    hand = _vec(points[wrist], hand_tip)
    if any(math.hypot(*v) < 1e-6 for v in (down, upper, fore, hand)):
        return None
    return (
        mirror * signed_angle(down, upper),
        mirror * signed_angle(upper, fore),
        mirror * signed_angle(fore, hand),
    )


def _wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def relative_arm_samples(observations: Sequence[tuple[float, tuple[float, float, float]]]) -> list[dict]:
    """Offsets from the first observation, unwrapped, glitches dropped."""
    if not observations:
        return []
    t0, first = observations[0]
    previous = first
    totals = [0.0, 0.0, 0.0]
    samples = [{"t": 0.0, "dshoulder": 0.0, "delbow": 0.0, "dwrist": 0.0}]
    rejected = 0
    for t, angles in observations[1:]:
        steps = [_wrap(a - p) for a, p in zip(angles, previous)]
        if any(abs(s) > MAX_ANGLE_STEP_DEG for s in steps) and rejected < MAX_REJECTED_IN_ROW:
            # A one-off detection glitch is skipped; a jump that persists for
            # several frames is a real fast motion and is accepted.
            rejected += 1
            continue
        rejected = 0
        previous = angles
        totals = [total + step for total, step in zip(totals, steps)]
        clamped = [round(max(-180.0, min(180.0, v)), 3) for v in totals]
        samples.append({"t": round(t - t0, 4), "dshoulder": clamped[0], "delbow": clamped[1], "dwrist": clamped[2]})
    return samples


def motion_amount(observations: Sequence[tuple[float, tuple[float, float, float]]]) -> float:
    """Total joint motion of one arm (degrees), glitches dropped."""
    samples = relative_arm_samples(observations)
    if not samples:
        return 0.0
    return sum(
        max(s[k] for s in samples) - min(s[k] for s in samples) for k in ("dshoulder", "delbow", "dwrist")
    )


def pick_side(tracks: dict, frames: int, min_ratio: float = 0.5) -> str:
    """The arm that moved most among those seen in enough frames."""
    seen = [s for s in ("right", "left") if len(tracks[s]) >= min_ratio * max(1, frames)] or ["right", "left"]
    return max(seen, key=lambda s: motion_amount(tracks[s]))


def summarize_arm(samples: Sequence[dict], frames: int, ratio: float) -> dict:
    def span(key: str) -> float:
        values = [s[key] for s in samples] or [0.0]
        return round(max(values) - min(values), 1)

    return {
        "frames": frames,
        "visible_ratio": round(ratio, 2),
        "shoulder_range_deg": span("dshoulder"),
        "elbow_range_deg": span("delbow"),
        "wrist_range_deg": span("dwrist"),
    }


def main() -> int:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

    parser = argparse.ArgumentParser(description="看手臂学动作")
    parser.add_argument("--name", required=True)
    parser.add_argument("--side", choices=("auto", "right", "left"), default="auto")
    parser.add_argument("--camera", type=int, default=None, help="local camera index; default: robot wrist camera")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-timeline", action="store_true", help="print per-0.5 s aggregate elbow stats")
    parser.add_argument("--no-mirror", action="store_true", help="do not turn the base to face the motion plane")
    args = parser.parse_args()

    model = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
    if not model.is_file():
        raise SystemExit(f"缺少姿态模型：{model}")
    landmarker = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_poses=1,
        )
    )
    if args.camera is None:
        import urllib.request as _rq

        import numpy as np

        status = json.load(_rq.urlopen(f"{args.server}/api/status", timeout=3))
        if status["robot"].get("smooth_tracking"):
            raise SystemExit("跟踪还在运行，摄像头会动。请先停止跟踪再示范。")

        class _RobotCamera:
            def read(self):
                try:
                    with _rq.urlopen(f"{args.server}/api/frame?t={time.time_ns()}", timeout=2) as r:
                        frame = cv2.imdecode(np.frombuffer(r.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
                    return frame is not None, frame
                except OSError:
                    return False, None

            def release(self):
                return None

        capture = _RobotCamera()
    else:
        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not capture.isOpened():
            raise SystemExit(f"打不开摄像头 {args.camera}")

    for remaining in range(args.countdown, 0, -1):
        print(f"{remaining}…", flush=True)
        time.sleep(1.0)
    print("开始示范", flush=True)

    tracks = {"right": [], "left": []}
    frames = 0
    last_ms = -1
    try:
        started = time.monotonic()
        while (now := time.monotonic() - started) < args.seconds:
            ok, frame = capture.read()
            if not ok:
                continue
            frames += 1
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            stamp_ms = max(int(now * 1000), last_ms + 1)  # MediaPipe needs strictly increasing
            last_ms = stamp_ms
            result = landmarker.detect_for_video(image, stamp_ms)
            if not result.pose_landmarks:
                continue
            landmarks = result.pose_landmarks[0]
            points = [(p.x * width, p.y * height) for p in landmarks]
            visibility = [p.visibility if p.visibility is not None else 1.0 for p in landmarks]
            for side in tracks:
                angles = arm_angles(points, visibility, side)
                if angles is not None:
                    tracks[side].append((now, angles))
    finally:
        capture.release()
        landmarker.close()
    print("示范结束", flush=True)

    side = args.side if args.side != "auto" else pick_side(tracks, frames)
    print(f"学习的手臂：{'右' if side == 'right' else '左'}臂", flush=True)
    observations = tracks[side]
    ratio = len(observations) / max(1, frames)
    samples = relative_arm_samples(observations)
    print(json.dumps(summarize_arm(samples, frames, ratio), ensure_ascii=False))
    if args.debug_timeline:
        # Aggregate only: per 0.5 s, raw elbow angle range seen vs. kept.
        raw = [(t, a[1]) for t, a in observations]
        kept = [(s["t"] + (observations[0][0] if observations else 0.0), s["delbow"]) for s in samples]
        for start in [k * 0.5 for k in range(int(args.seconds * 2))]:
            r = [v for t, v in raw if start <= t < start + 0.5]
            k = [v for t, v in kept if start <= t < start + 0.5]
            span = lambda xs: round(max(xs) - min(xs), 1) if xs else None
            print(f"t={start:.1f}s seen={len(r)} raw_elbow_span={span(r)} kept={len(k)} kept_elbow_span={span(k)}")
    if args.dry_run:
        return 0
    body = json.dumps(
        {"name": args.name, "visible_ratio": ratio, "side": side, "mirror": not args.no_mirror, "samples": samples}
    ).encode()
    request = urllib.request.Request(
        f"{args.server}/api/skills/imitate-arm", data=body, headers={"Content-Type": "application/json"}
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
