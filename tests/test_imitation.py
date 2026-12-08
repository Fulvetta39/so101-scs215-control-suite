import math
from pathlib import Path

import pytest

from jarvis.perception.imitate import hand_pose, is_jump, relative_samples, summarize, wrap_degrees
from jarvis.perception.types import UvPoint
from jarvis.robot.config import load_settings
from jarvis.robot.imitation import HandSample, ImitationGains, resample, retarget
from jarvis.robot.robot import JOINTS, ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher


def base_pose() -> dict[str, float]:
    return {joint: 0.0 for joint in JOINTS}


def identity_units(joint: str, degrees: float) -> float:
    return degrees


def no_clamp(joint: str, value: float) -> float:
    return value


def wave(n: int = 90, amplitude: float = 0.2) -> list[HandSample]:
    return [
        HandSample(t=i / 30, dx=amplitude * math.sin(2 * math.pi * i / 30), dy=0.0, droll=0.0)
        for i in range(n)
    ]


def test_wave_maps_to_pan_with_verified_sign() -> None:
    frames = retarget(wave(), base_pose(), identity_units, no_clamp)
    pans = [f["shoulder_pan"] for f in frames]
    # Hand toward image right (+dx) turns the camera toward image right (+pan).
    expected = 30.0 * math.tanh(90.0 * 0.2 / 30.0)
    assert max(pans) == pytest.approx(expected, rel=0.1)
    assert min(pans) == pytest.approx(-expected, rel=0.1)
    assert all(abs(f["wrist_flex"]) < 1e-9 and f["elbow_flex"] == 0.0 for f in frames)
    assert frames[-1] == base_pose()  # ends back at the viewing pose


def test_nod_maps_down_to_positive_wrist_flex_and_amplitude_is_capped() -> None:
    samples = [HandSample(t=i / 30, dx=0.0, dy=0.9 * min(1.0, i / 20), droll=0.0) for i in range(40)]
    frames = retarget(samples, base_pose(), identity_units, no_clamp, center=False)
    flex = [f["wrist_flex"] for f in frames]
    limit = ImitationGains().max_flex_deg
    assert limit * 0.85 < max(flex) < limit
    assert min(flex) >= 0.0


def test_retarget_respects_joint_clamp() -> None:
    frames = retarget(wave(amplitude=0.5), base_pose(), identity_units, lambda j, v: max(-5.0, min(5.0, v)))
    assert max(abs(f["shoulder_pan"]) for f in frames) <= 5.0


def test_retarget_rejects_short_or_still_or_invalid_motion() -> None:
    with pytest.raises(RobotError):
        retarget(wave(n=5), base_pose(), identity_units, no_clamp)
    still = [HandSample(t=i / 30, dx=0.0, dy=0.0, droll=0.0) for i in range(60)]
    with pytest.raises(RobotError):
        retarget(still, base_pose(), identity_units, no_clamp)
    bad = wave()
    bad[3] = HandSample(t=0.1, dx=float("nan"), dy=0.0, droll=0.0)
    with pytest.raises(RobotError):
        retarget(bad, base_pose(), identity_units, no_clamp)


def test_resample_fills_jittery_timestamps() -> None:
    samples = [HandSample(0.0, 0.0, 0, 0), HandSample(0.1, 0.1, 0, 0), HandSample(0.35, 0.35, 0, 0)]
    out = resample(samples, 20.0)
    assert len(out) == 8
    assert out[4].dx == pytest.approx(0.2)


def test_hand_pose_roll_unwrap_and_summary() -> None:
    points = [UvPoint(0.5, 0.5) for _ in range(21)]
    points[0] = UvPoint(0.5, 0.7)  # wrist below
    points[9] = UvPoint(0.5, 0.5)  # middle MCP above -> fingers up
    assert hand_pose(points)[2] == pytest.approx(0.0)
    points[9] = UvPoint(0.7, 0.7)  # fingers pointing image right -> +90 (clockwise)
    assert hand_pose(points)[2] == pytest.approx(90.0)
    assert wrap_degrees(190.0) == pytest.approx(-170.0)
    obs = [(0.0, (0.5, 0.5, 170.0)), (0.1, (0.6, 0.4, -170.0))]
    samples = relative_samples(obs)
    assert samples[1]["droll"] == pytest.approx(20.0)
    assert samples[1]["dx"] == pytest.approx(0.1) and samples[1]["dy"] == pytest.approx(-0.1)
    assert summarize(samples, 2, 1.0)["roll_range_deg"] == pytest.approx(20.0)


def test_learn_from_watching_saves_playable_skill(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    with pytest.raises(RobotError, match="画面"):
        teacher.learn_from_watching("挥手", wave(), hand_ratio=0.2)
    result = teacher.learn_from_watching("挥手", wave(amplitude=0.05), hand_ratio=0.9)
    assert result["ok"] and teacher.store.names() == ["挥手"]
    start = arm.positions()
    teacher.play("挥手", speed=1.0)
    assert arm.positions()["shoulder_pan"] == pytest.approx(start["shoulder_pan"], abs=0.01)
    arm.disconnect()


def test_imitate_endpoint_saves_without_moving(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot.server import app

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    samples = [{"t": s.t, "dx": s.dx, "dy": s.dy, "droll": s.droll} for s in wave(amplitude=0.05)]
    with TestClient(app) as client:
        before = client.get("/api/status").json()
        ok = client.post("/api/skills/imitate", json={"name": "挥手", "hand_ratio": 0.9, "samples": samples})
        assert ok.status_code == 200, ok.text
        assert "挥手" in client.get("/api/skills").json()["skills"]
        low = client.post("/api/skills/imitate", json={"name": "x", "hand_ratio": 0.2, "samples": samples})
        assert low.status_code == 409
        assert client.get("/api/status").json()["robot"]["stopped"] == before["robot"]["stopped"]


def test_one_sided_wave_is_centered_and_roll_ignored_by_default() -> None:
    # Hand starts at the left edge and only moves right of it, while rotating.
    samples = [
        HandSample(t=i / 30, dx=0.2 + 0.2 * math.sin(2 * math.pi * i / 30), dy=0.0, droll=30.0 * (i % 2))
        for i in range(90)
    ]
    frames = retarget(samples, base_pose(), identity_units, no_clamp)
    pans = [f["shoulder_pan"] for f in frames]
    assert max(pans) > 8.0 and min(pans) < -8.0
    assert all(f["wrist_roll"] == 0.0 for f in frames)


def test_big_casual_wave_saturates_softly() -> None:
    frames = retarget(wave(amplitude=0.8), base_pose(), identity_units, no_clamp)
    pans = [f["shoulder_pan"] for f in frames]
    limit = ImitationGains().max_pan_deg
    assert limit * 0.85 < max(pans) < limit and -limit < min(pans) < -limit * 0.85
    # Still a wave, not a flat-topped square: few frames sit near the limit.
    near_limit = sum(1 for p in pans if abs(p) > limit * 0.97)
    assert near_limit < len(pans) * 0.3


def test_jump_filter_rejects_detector_swaps() -> None:
    obs = [(0.0, (0.3, 0.5, 0.0))]
    assert not is_jump(obs, 1 / 30, (0.35, 0.5, 0.0))  # 1.5 widths/s: a fast wave
    assert is_jump(obs, 1 / 30, (0.8, 0.5, 0.0))  # 15 widths/s: another hand


def test_fast_wave_playback_keeps_amplitude_by_stretching_time(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    # 2.5 Hz wave, the kind of quick casual wave a visitor makes.
    fast = [
        HandSample(t=i / 30, dx=0.3 * math.sin(2 * math.pi * 2.5 * i / 30), dy=0.0, droll=0.0)
        for i in range(90)
    ]
    teacher.learn_from_watching("快挥", fast, hand_ratio=0.9)
    saved = teacher.store.load("快挥")["frames"]
    start = arm.positions()["shoulder_pan"]
    target_peak = max(abs(f["shoulder_pan"] - saved[0]["shoulder_pan"]) for f in saved)
    seen = []
    original_tick = teacher._tick

    def record(command, period):
        seen.append(command["shoulder_pan"])
        original_tick(command, period)

    teacher._tick = record
    result = teacher.play("快挥", speed=1.0)
    reached = max(abs(p - saved[0]["shoulder_pan"]) for p in seen)
    assert reached > target_peak * 0.9
    assert result["play_s"] > 3.0  # stretched, not rushed
    assert arm.positions()["shoulder_pan"] == pytest.approx(start, abs=0.5)
    arm.disconnect()


def test_wave_arc_up_down_is_damped_but_nod_is_kept() -> None:
    # Side-to-side wave whose fingertips also rise and fall (arc around the elbow).
    arc = [
        HandSample(
            t=i / 30,
            dx=0.3 * math.sin(2 * math.pi * i / 30),
            dy=0.2 * abs(math.sin(2 * math.pi * i / 30)),
            droll=0.0,
        )
        for i in range(90)
    ]
    frames = retarget(arc, base_pose(), identity_units, no_clamp)
    pan_span = max(f["shoulder_pan"] for f in frames) - min(f["shoulder_pan"] for f in frames)
    flex_span = max(f["wrist_flex"] for f in frames) - min(f["wrist_flex"] for f in frames)
    assert pan_span > 40.0 and flex_span < 3.0
    # A real nod (mostly vertical) still drives the wrist.
    nod = [HandSample(t=s.t, dx=s.dy * 0.3, dy=s.dx, droll=0.0) for s in arc]
    frames = retarget(nod, base_pose(), identity_units, no_clamp)
    flex_span = max(f["wrist_flex"] for f in frames) - min(f["wrist_flex"] for f in frames)
    assert flex_span > 20.0
