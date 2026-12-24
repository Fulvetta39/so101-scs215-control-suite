"""Watch the operator once and record a draft motion, choosing hand or arm.

One recording runs both detectors on the robot's wrist-camera frames:
MediaPipe Hands (planar hand motion, see imitate.py) and MediaPipe Pose
(shoulder/elbow/wrist angles, see arm_imitate.py). Afterwards it decides which
one describes the demonstration:

* the fingers opened and closed while the palm stayed -> the gripper does that
* the arm's angles do not fit the hand's path   -> hand imitation (the arm was guessed)
* the whole arm was visible and clearly moved  -> arm imitation (mirrored)
* otherwise, a hand was visible enough          -> hand imitation (pan/flex)

The result is sent to the robot service as a draft; nothing is stored until
the operator presses "存储" on the page. No frames or landmarks are kept.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from .arm_imitate import arm_angles, motion_amount, pick_side, relative_arm_samples
from .imitate import hand_pose, is_jump, relative_samples
from .opening import grip_samples, hand_opening

ARM_MIN_RATIO = 0.5
ARM_MIN_MOTION_DEG = 30.0  # shoulder + elbow + wrist range
HAND_MIN_RATIO = 0.4


MIN_AGREEMENT = 0.6  # share of the arm's motion that the hand's path must explain
HAND_MIN_TRAVEL = 0.08  # image widths/heights; a hand that stays put says nothing about the arm


def arm_agreement(arm_obs, hand_obs) -> float | None:
    """Share of the arm's angle changes that the hand's path accounts for.

    Bending a real arm carries the hand along. At close range the body model
    guesses an arm that is mostly out of the picture: its angles then jump about
    while the hand, which is measured well, moves smoothly (2026-12-20: three
    waves came out as a dozen jerks). None if there is too little to compare.
    """
    import numpy as np

    hand = {t: pose[:2] for t, pose in hand_obs}
    both = [(hand[t], angles) for t, angles in arm_obs if t in hand]
    if len(both) < 12:
        return None
    at = np.array([h for h, _ in both], dtype=float)
    at -= at.mean(axis=0)
    if np.ptp(at, axis=0).max() < HAND_MIN_TRAVEL:
        return None
    x, y = at.T
    shape = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
    angles = np.unwrap(np.radians([a for _, a in both]), axis=0)[:, :2]  # shoulder and elbow
    left = angles - shape @ np.linalg.lstsq(shape, angles, rcond=None)[0]
    total = float(((angles - angles.mean(axis=0)) ** 2).sum())
    return 1.0 - float((left**2).sum()) / total if total > 1e-9 else None


def choose_kind(
    frames: int, arm_seen: int, arm_motion: float, hand_seen: int, agreement: float | None = None
) -> str | None:
    total = max(1, frames)
    arm_ok = arm_seen / total >= ARM_MIN_RATIO
    if agreement is not None and agreement < MIN_AGREEMENT and hand_seen / total >= HAND_MIN_RATIO:
        return "hand"  # the arm was guessed, the hand was seen
    if arm_ok and arm_motion >= ARM_MIN_MOTION_DEG:
        return "arm"
    if hand_seen / total >= HAND_MIN_RATIO:
        return "hand"
    if arm_ok:
        return "arm"
    return None


def main() -> int:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

    from .pipeline import PerceptionPipeline

    parser = argparse.ArgumentParser(description="看我做：录一个新动作（草稿）")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    status = json.load(urllib.request.urlopen(f"{args.server}/api/status", timeout=3))
    if status["robot"].get("smooth_tracking"):
        print("录制失败：跟踪还在运行，摄像头会动。请先停止跟踪。", flush=True)
        return 1

    model = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_poses=1,
        )
    )

    def fetch():
        try:
            with urllib.request.urlopen(f"{args.server}/api/frame?t={time.time_ns()}", timeout=2) as r:
                return cv2.imdecode(np.frombuffer(r.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            return None

    for remaining in range(args.countdown, 0, -1):
        print(f"{remaining}…", flush=True)
        time.sleep(1.0)
    print("开始，请做动作", flush=True)

    hand_obs: list = []
    openings: list = []
    tracks = {"right": [], "left": []}
    frames, last_ms = 0, -1
    try:
        with PerceptionPipeline(hand_confidence=0.35) as hands:
            started = time.monotonic()
            while (now := time.monotonic() - started) < args.seconds:
                frame = fetch()
                if frame is None:
                    continue
                frames += 1
                result = hands.process(frame, now)
                if result.hands:
                    hand = max(result.hands, key=lambda h: h.confidence)
                    opening = hand_opening(hand.landmarks_uv, frame.shape[1] / frame.shape[0])
                    if opening is not None:
                        openings.append((now, opening))
                    hp = hand_pose(hand.landmarks_uv)
                    if hp is not None and not is_jump(hand_obs, now, hp):
                        hand_obs.append((now, hp))
                height, width = frame.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                last_ms = max(int(now * 1000), last_ms + 1)
                found = pose.detect_for_video(image, last_ms)
                if found.pose_landmarks:
                    marks = found.pose_landmarks[0]
                    points = [(p.x * width, p.y * height) for p in marks]
                    visibility = [p.visibility if p.visibility is not None else 1.0 for p in marks]
                    for side in tracks:
                        angles = arm_angles(points, visibility, side)
                        if angles is not None:
                            tracks[side].append((now, angles))
    finally:
        pose.close()
    print("录制结束", flush=True)

    side = pick_side(tracks, frames)
    arm_obs = tracks[side]
    grip, fingers = grip_samples(openings, frames)
    agreement = arm_agreement(arm_obs, hand_obs)
    kind = "grip" if grip else choose_kind(frames, len(arm_obs), motion_amount(arm_obs), len(hand_obs), agreement)
    summary = {
        "frames": frames,
        "hand_ratio": round(len(hand_obs) / max(1, frames), 2),
        "arm_ratio": round(len(arm_obs) / max(1, frames), 2),
        "arm_motion_deg": round(motion_amount(arm_obs), 1),
        "agreement": None if agreement is None else round(agreement, 2),
        "fingers": fingers,
        "kind": kind,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if kind is None:
        print("录制失败：画面里没怎么看到手或手臂，请站到画面里再录一次。", flush=True)
        return 1
    label = {"arm": f"手臂动作（{'右' if side == 'right' else '左'}臂）", "hand": "手的动作", "grip": "手指张开合上"}[kind]
    print(f"识别为：{label}", flush=True)
    if args.dry_run:
        return 0

    if kind == "grip":
        path = "/api/skills/imitate-grip"
        body = {"samples": grip}
    elif kind == "arm":
        path = "/api/skills/imitate-arm"
        body = {
            "name": "新动作",
            "visible_ratio": len(arm_obs) / max(1, frames),
            "side": side,
            "draft": True,
            "samples": relative_arm_samples(arm_obs),
        }
    else:
        path = "/api/skills/imitate"
        body = {
            "name": "新动作",
            "hand_ratio": len(hand_obs) / max(1, frames),
            "draft": True,
            "samples": relative_samples(hand_obs),
        }
    request = urllib.request.Request(
        f"{args.server}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            print(json.loads(response.read())["message"], flush=True)
    except urllib.error.HTTPError as exc:
        print("录制失败：" + str(json.loads(exc.read()).get("detail")), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
