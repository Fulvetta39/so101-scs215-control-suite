from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.robot.config import RobotSettings
from jarvis.robot.robot import ArmController
from jarvis.robot.skills import SkillStore, SkillTeacher


@pytest.fixture
def arm(tmp_path: Path):
    arm = ArmController(RobotSettings(poses_file=tmp_path / "poses.json"))
    arm.connect()
    yield arm
    arm.disconnect()


def pinch(arm, width: float) -> list[float]:
    """Make the mock jaws stop at an object of this width; returns sent goals."""
    goals: list[float] = []
    send = arm.backend.send_positions

    def blocked(positions):
        if "gripper" in positions:
            goals.append(positions["gripper"])
            positions = {**positions, "gripper": max(width, positions["gripper"])}
        return send(positions)

    arm.backend.send_positions = blocked
    return goals


def test_grip_squeezes_past_contact_but_never_stalls_shut(arm) -> None:
    goals = pinch(arm, 20.0)
    assert arm.grip()["held"]
    assert arm.grip_goal == pytest.approx(12.0)
    assert goals[-1] == pytest.approx(12.0) and min(goals) >= 12.0


def test_thin_pen_counts_as_held(arm) -> None:
    pinch(arm, 4.0)
    assert arm.grip()["held"] and arm.grip_goal == pytest.approx(2.0)  # half the push, not shut


def test_empty_gripper_says_so(arm) -> None:
    assert not arm.grip()["held"]
    assert arm.grip_goal is None


def test_motions_keep_the_grip_until_release(arm, tmp_path: Path) -> None:
    goals = pinch(arm, 20.0)
    arm.grip()
    goals.clear()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    start = arm.positions()
    frames = [{**start, "shoulder_pan": start["shoulder_pan"] + i} for i in range(6)]
    teacher.play("移动", 1.0, _skill={"rate_hz": 30.0, "frames": frames})
    assert goals and set(goals) == {arm.grip_goal}
    arm.release()
    assert arm.grip_goal is None and arm.positions()["gripper"] >= 60.0
