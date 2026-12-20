from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from jarvis.robot import server
from jarvis.robot.commands import CommandRunner
from jarvis.robot.config import RobotSettings
from jarvis.robot.reach import describe, plan_shift
from jarvis.robot.robot import ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher
from jarvis.robot.tictactoe import Geometry
from jarvis.robot.voice import TOOLS, Intent, fix_terms, spell_out
from test_tictactoe import to_degrees

LIMITS = {j: (-100.0, 100.0) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
REST = {"shoulder_pan": -8.0, "shoulder_lift": -99.0, "elbow_flex": 99.0, "wrist_flex": 79.0, "wrist_roll": -81.0, "gripper": 4.0}
OUT = {"shoulder_pan": -6.0, "shoulder_lift": 6.0, "elbow_flex": -8.0, "wrist_flex": -38.0, "wrist_roll": -81.0, "gripper": 4.0}


@pytest.mark.parametrize("start", [REST, OUT])
@pytest.mark.parametrize("wish", [(5, 0, 0), (20, -20, 0), (0, 5, 0), (-10, 0, 0), (3, 3, -6), (40, 40, 0)])
def test_the_gripper_goes_where_it_says_within_limits_and_above_the_desk(start, wish) -> None:
    arm = Geometry(to_degrees)
    try:
        frames, reached = plan_shift(start, *wish, to_degrees, LIMITS)
    except RobotError as exc:
        assert "够不着" in str(exc)
        return
    tips = np.array([arm.tip(f)[:3] for f in frames])
    out = tips[0][:2] / np.hypot(*tips[0][:2])
    moved = tips[-1] - tips[0]
    got = (moved[2], moved[:2] @ out, moved[:2] @ np.array([-out[1], out[0]]))
    assert np.allclose(np.array(got) * 100, reached, atol=0.1)
    assert all(abs(r) <= abs(w) + 0.1 and r * w >= -0.01 for r, w in zip(reached, wish))
    assert tips[:, 2].min() >= min(tips[0][2], 0.015) - 0.003
    for a, b in zip(frames, frames[1:]):
        assert all(abs(b[j]) <= 100.0 + 1e-6 for j in b)
        assert max(abs(b[j] - a[j]) for j in b) < 8.0  # no jumps
        assert b["gripper"] == a["gripper"] and b["wrist_roll"] == a["wrist_roll"]


def test_says_when_it_falls_short() -> None:
    assert describe((20, -12.2, 0), (20, -20, 0)) == "好，往上 20 厘米，往后 12 厘米，再远就够不着了。"
    assert describe((0, 5, 0), (0, 5, 0)) == "好，往前 5 厘米。"
    with pytest.raises(RobotError):
        plan_shift(OUT, 0, 0, 0, to_degrees, LIMITS)
    with pytest.raises(RobotError):
        plan_shift(OUT, float("nan"), 0, 0, to_degrees, LIMITS)


def test_misheard_servo_words_are_put_right() -> None:
    assert fix_terms("讓2號墮姬向後轉動") == "讓2号舵机向後轉動"
    assert fix_terms("找二號篤姬向後轉") == "找二号舵机向後轉"
    assert fix_terms("把2號剁雞王後傳") == "把2号舵机王後傳"
    assert fix_terms("二後墮姬往後傳") == "二号舵机往後傳"
    assert fix_terms("二好不是一號") == "二号不是一號"
    assert fix_terms("两好了吗，然后再往后") == "两好了吗，然后再往后"
    assert fix_terms("讓甲爪往上抬") == "讓夹爪往上抬"
    assert fix_terms("桌上有多少机器") == "桌上有多少机器"


def test_a_bare_back_means_the_whole_gripper() -> None:
    assert spell_out("往後") == "夹爪整体往后移动"
    assert spell_out("往前一点。") == "夹爪整体往前移动一点"
    for other in ("往后看", "向左转20度", "2号舵机往后转", "往上看"):
        assert spell_out(other) == other


@pytest.fixture
def runner(tmp_path: Path):
    arm = ArmController(RobotSettings(poses_file=tmp_path / "poses.json"))
    arm.settings.joint_limits.update(LIMITS)
    arm.connect()
    arm.backend.send_positions(OUT)
    yield CommandRunner(arm, SkillTeacher(arm, SkillStore(tmp_path / "skills.json")), None)
    arm.disconnect()


def wait(runner) -> None:
    deadline = time.monotonic() + 20
    while runner.moving and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not runner.moving and runner.last_error is None


def test_voice_turns_a_numbered_servo_and_moves_the_gripper(runner) -> None:
    class Runtime:
        commands, arm = runner, runner.arm
        face_follow = see_act = None

    assert {"move_gripper", "turn_servo"} <= {t["function"]["name"] for t in TOOLS}
    before = runner.arm.positions()
    reply, kind = server._act(Runtime, Intent("turn_servo", "", {"servo": 2, "direction": "back", "degrees": 20}))
    wait(runner)
    after = runner.arm.positions()
    assert kind == "move" and reply == "好，2 号舵机转 20 度。"
    assert runner.arm.to_degrees("shoulder_lift", after["shoulder_lift"] - before["shoulder_lift"]) == pytest.approx(-20, abs=0.5)
    assert all(after[j] == pytest.approx(before[j], abs=0.1) for j in before if j != "shoulder_lift")

    reply, _ = server._act(Runtime, Intent("move_gripper", "", {"moves": [{"direction": "up", "cm": 2}, {"direction": "back", "cm": "oops"}]}))
    wait(runner)
    assert reply == "好，往上 2 厘米。"
    runner.go_home()  # "回到原位" undoes both
    wait(runner)
    assert all(runner.arm.positions()[j] == pytest.approx(before[j], abs=0.1) for j in before)

    assert "几号舵机" in server._act(Runtime, Intent("turn_servo", "", {"servo": 9, "direction": "back", "degrees": 20}))[0]
    runner.arm.backend.send_positions({**OUT, "shoulder_lift": -100.0})
    with pytest.raises(RobotError, match="到头"):
        server._act(Runtime, Intent("turn_servo", "", {"servo": 2, "direction": "back", "degrees": 20}))
    runner.arm.emergency_stop()
    for intent in (Intent("turn_servo", "", {"servo": 1, "direction": "right", "degrees": 20}), Intent("move_gripper", "", {"moves": [{"direction": "up", "cm": 5}]})):
        with pytest.raises(RobotError, match="恢复"):
            server._act(Runtime, intent)
