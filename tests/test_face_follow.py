from __future__ import annotations

import sys
import time
from pathlib import Path

from jarvis.robot.face_follow import FaceFollower


def test_gate_follows_only_when_idle_and_wanted(tmp_path: Path) -> None:
    busy = {"now": False}
    follower = FaceFollower(tmp_path, lambda: busy["now"])
    assert follower.allowed()
    busy["now"] = True
    assert not follower.allowed()
    busy["now"] = False
    assert not follower.allowed()  # a short rest after the task ends
    follower._hold_until = 0.0
    assert follower.allowed()
    follower.pause()
    assert not follower.allowed()
    follower.resume()
    assert follower.allowed()
    follower.hold(60)
    assert not follower.allowed()


def test_child_process_start_and_stop(tmp_path: Path) -> None:
    follower = FaceFollower(tmp_path, lambda: False, command=[sys.executable, "-c", "import time; time.sleep(30)"])
    assert follower.start() is None and follower.running
    follower.stop()
    assert not follower.running


def _server(monkeypatch, tmp_path: Path):
    from fastapi.testclient import TestClient

    from jarvis.robot import server

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    return server, TestClient(server.app)


def test_smooth_endpoint_obeys_the_follower(monkeypatch, tmp_path: Path) -> None:
    server, client = _server(monkeypatch, tmp_path)
    with client:
        runtime = client.app.state.runtime
        runtime.face_follow = FaceFollower(tmp_path, lambda: server._busy(runtime))
        token = runtime.face_follow.token
        stranger = client.post("/api/servo/smooth", json={"deltas": {"shoulder_pan": 1.0}})
        assert stranger.json().get("ignored")
        ours = client.post(f"/api/servo/smooth?follow={token}", json={"deltas": {"shoulder_pan": 1.0}})
        assert ours.status_code == 200 and not ours.json().get("ignored")
        time.sleep(0.05)
        runtime.face_follow.pause()
        paused = client.post(f"/api/servo/smooth?follow={token}", json={"deltas": {"shoulder_pan": 1.0}})
        assert paused.json().get("ignored")
        assert not runtime.arm.status().get("smooth_tracking")


def test_voice_look_at_me_and_stop_looking(monkeypatch, tmp_path: Path) -> None:
    from jarvis.robot.voice import Intent

    server, client = _server(monkeypatch, tmp_path)
    monkeypatch.setattr(server, "face_visible", lambda: True)
    with client:
        runtime = client.app.state.runtime
        follower = FaceFollower(tmp_path, lambda: False, command=[sys.executable, "-c", "import time; time.sleep(30)"])
        runtime.face_follow = follower
        follower.start()
        try:
            _, kind = server._act(runtime, Intent("stop_looking", "好", {}))
            assert kind == "unfollow" and not follower.wanted
            _, kind = server._act(runtime, Intent("look_at_me", "好", {}))
            assert kind == "follow" and follower.allowed()
            server._act(runtime, Intent("move", "好", {"offsets": {"turn_right": 10}}))
            assert not follower.allowed() and not follower.wanted  # stays there until asked back
            server._act(runtime, Intent("look_at_me", "好", {}))
            assert follower.allowed()
            monkeypatch.setattr(runtime.commands, "perform", lambda frames: None)
            server._act(runtime, Intent("perform_motion", "好", {"keyframes": []}))
            assert follower.wanted  # a nod does not end the following
        finally:
            follower.stop()


def _camera(face, start=(0.0, 0.0)):
    """A camera on two joints and a face at (pan, tilt); the search only moves and asks."""
    at = {"shoulder_pan": start[0], "wrist_flex": start[1]}
    moves: list[dict] = []

    def move(offsets):
        moves.append(offsets)
        for joint, deg in offsets.items():
            at[joint] += deg

    def visible():
        return abs(face[0] - at["shoulder_pan"]) < 25 and abs(face[1] - at["wrist_flex"]) < 15

    return at, moves, move, visible


def test_search_looks_up_when_only_the_body_shows(tmp_path: Path) -> None:
    from jarvis.robot.face_follow import search_for_face

    follower = FaceFollower(tmp_path, lambda: False)
    at, moves, move, visible = _camera((0.0, -30.0))
    assert search_for_face(follower, move, visible=visible, look_time_s=0.01)
    assert all("shoulder_pan" not in m for m in moves)  # straight up, no turning about
    assert not follower.searching and follower.allowed()


def test_search_first_lifts_the_camera_off_the_desk_and_looks_all_round(tmp_path: Path) -> None:
    from jarvis.robot.face_follow import search_for_face

    for face in [(0, 0), (-60, -20), (60, -30), (35, 5), (-35, -30)]:
        follower = FaceFollower(tmp_path, lambda: False)
        at, _moves, move, visible = _camera(face, start=(0.0, 60.0))  # it was looking at the desk
        assert search_for_face(follower, move, visible=visible, level=lambda: at.update(wrist_flex=0.0), look_time_s=0.01), face


def test_search_gives_up_and_comes_back(tmp_path: Path) -> None:
    from jarvis.robot.face_follow import search_for_face

    follower = FaceFollower(tmp_path, lambda: False)
    at, _moves, move, visible = _camera((170.0, 0.0))
    assert not search_for_face(follower, move, visible=visible, look_time_s=0.01)
    assert at == {"shoulder_pan": 0.0, "wrist_flex": 0.0}


def test_stop_tracking_ends_the_following_without_locking_the_arm(monkeypatch, tmp_path: Path) -> None:
    server, client = _server(monkeypatch, tmp_path)
    with client:
        runtime = client.app.state.runtime
        runtime.face_follow = follower = FaceFollower(tmp_path, lambda: server._busy(runtime))
        answer = client.post("/api/voice", data={"text": "停止追踪吧"}).json()
        assert answer["command"] == "unfollow" and not follower.wanted
        assert not runtime.arm.status()["stopped"]
        assert client.post("/api/voice", data={"text": "停"}).json()["command"] == "stop"
        assert runtime.arm.status()["stopped"]


def test_stop_tracking_during_a_search_is_not_undone_by_its_end(tmp_path: Path) -> None:
    from jarvis.robot.face_follow import search_for_face

    follower = FaceFollower(tmp_path, lambda: False)
    search_for_face(follower, lambda offsets: follower.pause(), visible=lambda: False,
                    stopped=lambda: not follower.wanted, look_time_s=0.01)
    assert not follower.wanted and not follower.searching
