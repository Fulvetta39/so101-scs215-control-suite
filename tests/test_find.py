from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from jarvis.robot.find import PANS, TILTS, ObjectFinder
from jarvis.robot.see_act import CLEAR_VIEW_Y

LIMITS = {"shoulder_pan": (-75.0, 75.0), "wrist_flex": (-60.0, 45.0)}


class World:
    """A camera on two joints and one object at a fixed angle."""

    def __init__(self, at=None, ghost_looks=0):
        self.at = at  # (pan, tilt) of the object, or None
        self.pose = {"shoulder_pan": 0.0, "wrist_flex": 0.0}
        self.moves: list[dict] = []
        self.looks = 0
        self.ghost_looks = ghost_looks  # first N looks claim to see it anyway
        self.halted = False
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self._see)))

    def move(self, offsets):
        self.moves.append(offsets)
        for joint, deg in offsets.items():
            low, high = LIMITS[joint]
            self.pose[joint] = max(low, min(high, self.pose[joint] + deg))

    def _see(self, **_kwargs):
        self.looks += 1
        report = {"visible": False}
        if self.looks <= self.ghost_looks:
            report = {"visible": True, "x": 900, "y": 500}
        elif self.at:
            x = 500 + 1000 * (self.at[0] - self.pose["shoulder_pan"]) / 55
            y = 500 + 1000 * (self.at[1] - self.pose["wrist_flex"]) / 35
            if 0 <= x <= 1000 and 0 <= y <= 1000:
                report = {"visible": True, "x": x, "y": y, "where": "在键盘右边"}
        call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(report)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])

    def find(self, target="杯子"):
        notes: list[str] = []
        finder = ObjectFinder(
            self.client, "vl", frame=lambda: b"jpg", angles=lambda: dict(self.pose), move=self.move,
            stopped=lambda: self.halted, settle_s=0,
        )
        return finder.find(target, notes.append)


def test_finds_and_centres_an_object_anywhere_on_the_desk() -> None:
    for at in [(0, 5), (60, 30), (-60, 30), (25, 40), (-75, 12)]:
        world = World(at)
        assert world.find() == "找到杯子了，在键盘右边。", at
        x = 0.5 + (at[0] - world.pose["shoulder_pan"]) / 55
        y = 0.5 + (at[1] - world.pose["wrist_flex"]) / 35
        assert abs(x - 0.5) < 0.1 and abs(y - CLEAR_VIEW_Y) < 0.1, at  # above the gripper


def test_in_view_already_means_no_sweep() -> None:
    world = World((0, -4))
    world.find()
    assert world.moves == []


def test_missing_object_is_admitted_and_the_camera_returns() -> None:
    world = World(None)
    assert "没看到杯子" in world.find()
    assert world.pose == {"shoulder_pan": 0.0, "wrist_flex": 0.0}
    assert world.looks <= 1 + len(PANS) * len(TILTS)


def test_false_sighting_does_not_end_the_search() -> None:
    world = World((-60, 30), ghost_looks=1)
    assert world.find().startswith("找到杯子")


def test_stop_ends_the_search_without_another_move() -> None:
    world = World(None)
    move = world.move

    def move_then_stop(offsets):
        move(offsets)
        world.halted = True

    world.move = move_then_stop
    assert world.find() == "好，不找了。"
    assert len(world.moves) == 1


def test_voice_starts_the_search_on_the_mock_arm(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot import server
    from jarvis.robot.voice import Intent

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-only")
    with TestClient(server.app) as client:
        runtime = client.app.state.runtime
        runtime.finder.client = World((0, 0)).client  # always dead centre from here
        assert server._act(runtime, Intent("find_object", "", {}))[0] == "要我找什么？"
        reply, kind = server._act(runtime, Intent("find_object", "", {"target": "杯子"}))
        assert kind == "see_act" and "杯子" in reply
        runtime.see_act._thread.join(timeout=10)
        run = client.get("/api/voice/state").json()["see_act"]
        assert not run["running"] and run["lines"][-1] == {
            "id": run["lines"][-1]["id"], "kind": "final", "text": "找到杯子了，在键盘右边。",
        }
        assert "找到杯子" in runtime.voice.history[-1]["content"]
