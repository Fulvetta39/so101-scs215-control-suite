import math
from pathlib import Path

import pytest

from jarvis.perception.arm_imitate import arm_angles, pick_side, relative_arm_samples, summarize_arm
from jarvis.robot.config import load_settings
from jarvis.robot.imitation import ArmGains, ArmSample, retarget_arm
from jarvis.robot.robot import JOINTS, ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher


def pose(side_points: dict[int, tuple[float, float]]) -> tuple[list, list]:
    points = [(0.0, 0.0)] * 33
    points = list(points)
    for index, point in side_points.items():
        points[index] = point
    return points, [1.0] * 33


def raised_arm(mirror: bool = False):
    # Camera view, not mirrored: the person's right shoulder is on image left.
    # Right arm raised sideways to horizontal, elbow bent up 90°, hand bent 0°.
    rs, ls = (400.0, 300.0), (600.0, 300.0)
    elbow, wrist, tip = (300.0, 300.0), (300.0, 200.0), (300.0, 150.0)
    pts = {12: rs, 11: ls, 14: elbow, 16: wrist, 18: tip, 20: tip}
    if mirror:  # same posture with the left arm
        pts = {11: (600.0, 300.0), 12: (400.0, 300.0), 13: (700.0, 300.0), 15: (700.0, 200.0),
               17: (700.0, 150.0), 19: (700.0, 150.0)}
    return pose(pts)


def test_arm_angles_raise_and_elbow_bend_are_positive_for_both_sides() -> None:
    right = arm_angles(*raised_arm(), "right")
    left = arm_angles(*raised_arm(mirror=True), "left")
    assert right == pytest.approx((90.0, 90.0, 0.0))
    assert left == pytest.approx((90.0, 90.0, 0.0))


def test_arm_angles_need_visible_joints() -> None:
    points, visibility = raised_arm()
    visibility[14] = 0.1
    assert arm_angles(points, visibility, "right") is None


def test_relative_arm_samples_unwrap_and_drop_glitches() -> None:
    obs = [(0.0, (170.0, 0.0, 0.0)), (0.1, (-175.0, 10.0, 0.0)), (0.2, (60.0, 10.0, 0.0)), (0.3, (-170.0, 20.0, 5.0))]
    samples = relative_arm_samples(obs)
    assert [s["dshoulder"] for s in samples] == pytest.approx([0.0, 15.0, 20.0])
    assert samples[-1]["delbow"] == pytest.approx(20.0)
    assert summarize_arm(samples, 4, 0.75)["elbow_range_deg"] == pytest.approx(20.0)


def base_pose():
    return {joint: 0.0 for joint in JOINTS}


def swing(n=90, amp=40.0):
    return [ArmSample(i / 30, amp * math.sin(2 * math.pi * i / 45), amp * 0.5 * math.sin(2 * math.pi * i / 45), 0.0)
            for i in range(n)]


def test_retarget_arm_maps_joints_one_to_one_with_soft_limits() -> None:
    plus = ArmGains(elbow_sign=1.0, wrist_sign=1.0)
    frames = retarget_arm(swing(), base_pose(), lambda j, d: d, lambda j, v: v, gains=plus)
    lift = [f["shoulder_lift"] for f in frames]
    elbow = [f["elbow_flex"] for f in frames]
    gains = ArmGains()
    assert 25.0 < max(lift) < gains.max_shoulder_deg
    assert 15.0 < max(elbow) < gains.max_elbow_deg
    assert all(f["shoulder_pan"] == 0.0 and f["wrist_roll"] == 0.0 for f in frames)
    assert frames[-1] == base_pose()
    flipped = retarget_arm(swing(), base_pose(), lambda j, d: d, lambda j, v: v, gains=ArmGains(shoulder_sign=-1.0, elbow_sign=1.0, wrist_sign=1.0))
    assert min(f["shoulder_lift"] for f in flipped) == pytest.approx(-max(lift), rel=0.05)


def test_retarget_arm_rejects_still_or_short() -> None:
    with pytest.raises(RobotError):
        retarget_arm(swing(n=5), base_pose(), lambda j, d: d, lambda j, v: v)
    still = [ArmSample(i / 30, 0.0, 0.0, 0.0) for i in range(60)]
    with pytest.raises(RobotError):
        retarget_arm(still, base_pose(), lambda j, d: d, lambda j, v: v)


def test_learn_arm_from_watching_checks_visibility_and_saves(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    with pytest.raises(RobotError, match="手臂"):
        teacher.learn_arm_from_watching("抬手", swing(), visible_ratio=0.2)
    result = teacher.learn_arm_from_watching("抬手", swing(amp=10.0), visible_ratio=0.9)
    assert result["ok"] and teacher.store.names() == ["抬手"]
    start = arm.positions()
    teacher.play("抬手", speed=1.0)
    assert arm.positions()["shoulder_lift"] == pytest.approx(start["shoulder_lift"], abs=0.5)
    arm.disconnect()


def test_imitate_arm_endpoint(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot.server import app

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    samples = [{"t": s.t, "dshoulder": s.dshoulder, "delbow": s.delbow, "dwrist": s.dwrist} for s in swing(amp=10.0)]
    with TestClient(app) as client:
        ok = client.post("/api/skills/imitate-arm", json={"name": "抬手", "visible_ratio": 0.9, "samples": samples})
        assert ok.status_code == 200, ok.text
        low = client.post("/api/skills/imitate-arm", json={"name": "x", "visible_ratio": 0.1, "samples": samples})
        assert low.status_code == 409


def test_default_arm_signs_match_real_arm() -> None:
    frames = retarget_arm(swing(), base_pose(), lambda j, d: d, lambda j, v: v)
    peak = max(frames, key=lambda f: f["shoulder_lift"])
    assert peak["shoulder_lift"] > 0 and peak["elbow_flex"] < 0


def test_mirror_turn_ramps_base_out_and_back() -> None:
    clamp = lambda j, v: max(-100.0, min(100.0, v))
    frames = retarget_arm(swing(), base_pose(), lambda j, d: d, clamp, turn_deg=-90.0)
    pans = [f["shoulder_pan"] for f in frames]
    assert pans[0] == 0.0 and pans[-1] == 0.0
    assert min(pans) == pytest.approx(-90.0)
    # Eased ramp: no single step bigger than a 2 s smoothstep allows.
    assert max(abs(b - a) for a, b in zip(pans, pans[1:])) < 90.0 / 90 * 1.6
    # The arm motion itself happens while turned.
    turned = [f for f in frames if f["shoulder_pan"] == pytest.approx(-90.0)]
    assert max(f["shoulder_lift"] for f in turned) > 20.0


def test_learn_arm_mirrors_by_side(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    teacher.learn_arm_from_watching("右", swing(amp=10.0), visible_ratio=0.9, side="right")
    teacher.learn_arm_from_watching("左", swing(amp=10.0), visible_ratio=0.9, side="left")
    right = min(f["shoulder_pan"] for f in teacher.store.load("右")["frames"])
    left = max(f["shoulder_pan"] for f in teacher.store.load("左")["frames"])
    assert right < arm.positions()["shoulder_pan"] < left
    arm.disconnect()


def test_servo_fault_during_play_halts_and_reports(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    teacher.learn_arm_from_watching("抬手", swing(amp=10.0), visible_ratio=0.9, mirror=False)
    calls = {"n": 0}
    original = arm.backend.send_positions

    def flaky(positions):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("Input voltage error!")
        return original(positions)

    arm.backend.send_positions = flaky
    with pytest.raises(RobotError, match="舵机通信失败"):
        teacher.play("抬手", speed=1.0)
    assert arm.status()["stopped"] and "voltage" in arm.status()["last_error"]
    arm.disconnect()


def test_pick_side_prefers_the_arm_that_moves() -> None:
    still = [(i / 30, (5.0, 10.0, 0.0)) for i in range(30)]
    moving = [(i / 30, (5.0 + i, 10.0 + i, 0.0)) for i in range(30)]
    assert pick_side({"right": still, "left": moving}, 30) == "left"
    assert pick_side({"right": moving, "left": still}, 30) == "right"
    # An arm seen in too few frames is not chosen even if it "moved".
    assert pick_side({"right": still, "left": moving[:5]}, 30) == "right"


def test_motion_stays_off_the_lift_stop() -> None:
    clamp = lambda j, v: max(-100.0, min(100.0, v))
    base = base_pose()
    base["shoulder_lift"] = -100.0  # parked on the lower stop
    down = [ArmSample(i / 30, -20.0 * math.sin(math.pi * i / 60), 15.0 * math.sin(2 * math.pi * i / 30), 0.0)
            for i in range(60)]
    frames = retarget_arm(down, base, lambda j, d: d, clamp, turn_deg=-90.0)
    middle = frames[1:-1]
    moving = [f for f in middle if f["shoulder_pan"] == pytest.approx(-90.0)]
    assert moving and min(f["shoulder_lift"] for f in moving) >= -100.0 + ArmGains().lift_stop_margin_deg - 1e-9
    assert frames[-1]["shoulder_lift"] == -100.0


def test_persistent_fast_jump_is_accepted_not_latched() -> None:
    obs = [(i / 30, (0.0, 0.0, 0.0)) for i in range(5)]
    obs += [(0.2 + i / 30, (0.0, 0.0, 80.0)) for i in range(10)]  # fast real flick
    samples = relative_arm_samples(obs)
    assert len(samples) >= 12
    assert samples[-1]["dwrist"] == pytest.approx(80.0)


def test_turned_motion_rolls_camera_aside_and_holds_wrist_straight() -> None:
    clamp = lambda j, v: max(-100.0, min(100.0, v))
    base = base_pose()
    base["wrist_roll"] = 100.0
    base["wrist_flex"] = 48.0
    gains = ArmGains(wrist_flex_straight=10.0)
    frames = retarget_arm(swing(), base, lambda j, d: d, clamp, turn_deg=-90.0, gains=gains)
    turned = [f for f in frames if f["shoulder_pan"] == pytest.approx(-90.0)]
    assert all(f["wrist_roll"] == pytest.approx(10.0) for f in turned)
    assert all(f["wrist_flex"] == pytest.approx(10.0) for f in turned)
    assert frames[-1]["wrist_roll"] == 100.0 and frames[-1]["wrist_flex"] == 48.0
