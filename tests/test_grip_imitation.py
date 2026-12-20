from __future__ import annotations

import math
from pathlib import Path

import pytest

from jarvis.perception.opening import grip_samples, hand_opening
from jarvis.perception.types import UvPoint
from jarvis.robot.config import load_settings
from jarvis.robot.imitation import JAW_CLOSED, JAW_OPEN
from jarvis.robot.robot import ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher

ASPECT = 960 / 540


def hand(spread=0.0, thumb=0.9, curl=0.0, at=(0.5, 0.6), size=0.2, turn=0.0):
    """A hand pointing up: `spread` degrees between index and middle, `curl` 0 open .. 1 fist."""
    points = [(0.0, 0.0)] * 21
    for finger, (first, base, angle) in enumerate([(5, -0.25, -spread / 2), (9, 0.0, spread / 2), (13, 0.2, 5), (17, 0.4, 10)]):
        lean = math.radians(angle)
        for k in range(4):
            reach = 0.28 * k * (1 - 1.1 * curl)
            points[first + k] = (base + reach * math.sin(lean), -1.0 - reach * math.cos(lean))
    tip = points[8]
    for k in range(1, 5):
        points[k] = (tip[0] - thumb, tip[1]) if k == 4 else (-0.3, -0.2 * k)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    return [UvPoint((at[0] * ASPECT + size * (x * c - y * s)) / ASPECT, at[1] + size * (x * s + y * c)) for x, y in points]


def watch(pose, n=100):
    return [(i / 20, hand_opening(hand(**pose(i / 20)), ASPECT)) for i in range(n)]


def swing(t, low, high):  # opens once a second
    return low + (high - low) * (0.5 - 0.5 * math.cos(2 * math.pi * t))


@pytest.mark.parametrize("pose", [
    lambda t: {"spread": swing(t, 2, 32)},  # scissors, what was shown on 2026-12-20
    lambda t: {"thumb": swing(t, 0.1, 0.9)},
    lambda t: {"curl": swing(t, 0.0, 1.0)},
    lambda t: {"spread": swing(t, 2, 32), "at": (0.5 + 0.03 * math.sin(t), 0.6), "size": 0.1},  # further off, not quite still
])
def test_fingers_opening_and_closing_are_for_the_gripper(pose) -> None:
    samples, summary = grip_samples(watch(pose), 100)
    assert samples, summary
    opened = [s["open"] for s in samples]
    assert sum(a < 0.5 <= b for a, b in zip(opened, opened[1:])) == 5  # five times, as shown
    assert min(opened) == 0.0 and max(opened) == 1.0


@pytest.mark.parametrize("pose", [
    lambda t: {"spread": 12, "at": (0.5 + 0.2 * math.sin(6 * t), 0.6)},  # a wave of the whole hand
    lambda t: {"spread": 12, "turn": 25 * math.sin(6 * t)},  # a wave from the wrist
    lambda t: {"spread": 12 + 3 * math.sin(6 * t)},  # held still
    lambda t: {"spread": swing(t, 2, 32), "at": (0.5, 0.8 - 0.12 * t)},  # an arm being raised
])
def test_waving_is_not(pose) -> None:
    samples, summary = grip_samples(watch(pose), 100)
    assert not samples, summary


def test_a_hand_seldom_seen_is_not_enough() -> None:
    assert grip_samples(watch(lambda t: {"spread": swing(t, 2, 32)}, 30), 100) == ([], {})


def test_only_the_jaws_move_and_a_held_pen_is_not_dropped(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    before = arm.positions()
    result = teacher.learn_grip_from_watching([(i / 20, swing(i / 20, 0, 1)) for i in range(60)])
    assert result["kind"] == "grip" and result["message"].startswith("录好了夹爪开合")
    frames = teacher._draft["frames"]
    jaws = [f["gripper"] for f in frames]
    assert min(jaws) < JAW_CLOSED + 8 and max(jaws) > JAW_OPEN - 8
    assert all(f[j] == pytest.approx(before[j]) for f in frames for j in before if j != "gripper")
    arm.grip_goal = 4.0
    with pytest.raises(RobotError, match="松开"):
        teacher.play_draft()
    assert arm.positions() == before
    arm.disconnect()


def test_the_endpoint_keeps_a_draft_without_moving(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot import server

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    with TestClient(server.app) as client:
        before = client.app.state.runtime.arm.positions()
        samples = [{"t": i / 20, "open": swing(i / 20, 0, 1)} for i in range(60)]
        assert client.post("/api/skills/imitate-grip", json={"samples": samples}).json()["kind"] == "grip"
        assert client.app.state.runtime.arm.positions() == before
        assert client.post("/api/skills/imitate-grip", json={"samples": [{"t": 0, "open": 3}]}).status_code == 422
