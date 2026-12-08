import threading
import time
from pathlib import Path

import pytest

from jarvis.robot.config import load_settings
from jarvis.robot.robot import JOINTS, ArmController, RobotError
from jarvis.robot import skills as skills_module
from jarvis.robot.skills import (
    SkillStore,
    SkillTeacher,
    clean_name,
    smooth_frames,
    trim_idle,
)


def frame(**values: float) -> dict[str, float]:
    base = {joint: 0.0 for joint in JOINTS}
    base.update(values)
    return base


def make_teacher(tmp_path: Path) -> tuple[ArmController, SkillTeacher]:
    settings = load_settings("config.toml")
    arm = ArmController(settings.robot)
    arm.connect()
    return arm, SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))


def test_smooth_and_trim_remove_noise_and_idle_ends() -> None:
    frames = [frame()] * 10 + [frame(shoulder_pan=float(i)) for i in range(1, 11)] + [frame(shoulder_pan=10.0)] * 10
    trimmed = trim_idle(smooth_frames(frames))
    assert len(trimmed) < len(frames)
    assert trimmed[0]["shoulder_pan"] < 1.0
    assert trimmed[-1]["shoulder_pan"] == pytest.approx(10.0, abs=0.5)
    assert trim_idle([frame()] * 5) == [frame()]


def test_clean_name_rules() -> None:
    assert clean_name("  挥手   一下 ") == "挥手 一下"
    with pytest.raises(RobotError):
        clean_name("   ")
    with pytest.raises(RobotError):
        clean_name("x" * 33)


def test_teach_then_play_reproduces_motion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(skills_module, "PLAY_MAX_DEG_PER_S", 600.0)
    monkeypatch.setattr(skills_module, "APPROACH_MAX_DEG_PER_S", 600.0)
    arm, teacher = make_teacher(tmp_path)
    start = arm.positions()

    teacher.start()
    assert teacher.teaching
    assert arm._torque_off
    with pytest.raises(RobotError):
        arm.positions()  # other motion is blocked while teaching

    def operator_moves_arm() -> None:
        for step in range(1, 16):
            arm.backend.positions["shoulder_pan"] = start["shoulder_pan"] + step
            time.sleep(0.02)

    mover = threading.Thread(target=operator_moves_arm)
    mover.start()
    mover.join()
    time.sleep(0.2)
    result = teacher.stop("挥手")
    assert result["ok"] and result["frames"] >= 5
    assert not teacher.teaching and not arm._torque_off
    assert teacher.store.names() == ["挥手"]

    arm.backend.send_positions(start)  # put the arm back at the start
    played = teacher.play("挥手", speed=1.0)
    assert played["ok"]
    assert arm.positions()["shoulder_pan"] == pytest.approx(start["shoulder_pan"] + 15, abs=0.6)
    arm.disconnect()


def test_playback_respects_speed_cap(tmp_path: Path) -> None:
    arm, teacher = make_teacher(tmp_path)
    here = arm.positions()
    moved = dict(here, shoulder_pan=here["shoulder_pan"] + 4.0)
    teacher.store.save("small", [here, moved], rate_hz=30.0)

    sent: list[dict[str, float]] = []
    original = arm.backend.send_positions

    def recording_send(positions):
        sent.append(dict(positions))
        return original(positions)

    arm.backend.send_positions = recording_send
    teacher.play("small", speed=0.5)
    cap_units = arm.to_units("shoulder_pan", skills_module.PLAY_MAX_DEG_PER_S * 0.5 / skills_module.PLAY_RATE_HZ)
    pans = [here["shoulder_pan"]] + [p["shoulder_pan"] for p in sent]
    assert max(abs(b - a) for a, b in zip(pans, pans[1:])) <= cap_units + 1e-6
    assert pans[-1] == pytest.approx(moved["shoulder_pan"])
    arm.disconnect()


def test_playback_clamps_to_joint_limits(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(skills_module, "PLAY_MAX_DEG_PER_S", 600.0)
    monkeypatch.setattr(skills_module, "APPROACH_MAX_DEG_PER_S", 600.0)
    arm, teacher = make_teacher(tmp_path)
    here = arm.positions()
    low, high = arm.settings.joint_limits["shoulder_pan"]
    beyond = dict(here, shoulder_pan=high + 50.0)
    teacher.store.save("far", [here, beyond], rate_hz=30.0)
    sent: list[float] = []
    original = arm.backend.send_positions
    arm.backend.send_positions = lambda p: (sent.append(p["shoulder_pan"]), original(p))[1]
    teacher.play("far", speed=1.0)
    assert max(sent) <= high
    arm.disconnect()


def test_halt_interrupts_playback(tmp_path: Path) -> None:
    arm, teacher = make_teacher(tmp_path)
    here = arm.positions()
    far = dict(here, shoulder_pan=here["shoulder_pan"] + 40.0)
    teacher.store.save("slow", [here, far], rate_hz=30.0)
    errors: list[Exception] = []

    def run() -> None:
        try:
            teacher.play("slow", speed=0.1)
        except RobotError as exc:
            errors.append(exc)

    player = threading.Thread(target=run)
    player.start()
    time.sleep(0.3)
    arm.halt()
    player.join(timeout=3.0)
    assert not player.is_alive()
    assert errors and "中断" in str(errors[0])
    arm.disconnect()


def test_too_short_demo_is_not_saved_and_torque_returns(tmp_path: Path) -> None:
    arm, teacher = make_teacher(tmp_path)
    teacher.start()
    time.sleep(0.1)
    with pytest.raises(RobotError):
        teacher.stop("nothing")
    assert not teacher.teaching and not arm._torque_off
    assert teacher.store.names() == []
    arm.positions()  # motion allowed again
    arm.disconnect()


def test_unknown_skill_lists_known_names(tmp_path: Path) -> None:
    arm, teacher = make_teacher(tmp_path)
    here = arm.positions()
    teacher.store.save("点头", [here] * 6, rate_hz=30.0)
    with pytest.raises(RobotError, match="点头"):
        teacher.play("挥手")
    arm.disconnect()


def test_skill_endpoints(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot.server import app

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    with TestClient(app) as client:
        assert client.get("/api/skills").json()["teaching"] is False
        assert client.post("/api/skills/teach/start").status_code == 200
        assert client.get("/api/skills").json()["teaching"] is True
        assert client.post("/api/skills/teach/start").status_code == 409
        assert client.post("/api/skills/teach/cancel").json()["ok"] is True
        missing = client.post("/api/skills/nothing/play", json={"speed": 0.5})
        assert missing.status_code == 409
        assert client.post("/api/skills/x/play", json={"speed": 5}).status_code == 422
