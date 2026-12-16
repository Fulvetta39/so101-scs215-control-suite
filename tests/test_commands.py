import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from jarvis.robot.commands import Command, CommandRunner, parse
from jarvis.robot.config import load_settings
from jarvis.robot.imitation import HandSample
from jarvis.robot.robot import ArmController
from jarvis.robot.skills import SkillStore, SkillTeacher
from jarvis.robot.voice import VoiceService
from jarvis.robot.watcher import WatchRunner, python_command


@pytest.mark.parametrize(
    "said, library, draft, expected",
    [
        ("停。", [], False, Command("stop")),
        ("别动！", ["挥手"], True, Command("stop")),
        ("录一个新动作", [], False, Command("record")),
        ("看我做", [], False, Command("record")),
        ("重录", [], True, Command("record")),
        ("存起来，叫挥手。", [], True, Command("save", "挥手")),
        ("保存，名字叫打招呼", [], True, Command("save", "打招呼")),
        ("存起来", [], True, Command("ask_name")),
        ("播放", [], True, Command("play_draft")),
        ("播放", [], False, None),
        ("做一下挥手", ["挥手"], False, Command("play", "挥手")),
        ("挥手", ["挥手"], False, Command("play", "挥手")),
        ("你都会哪些动作？", ["挥手"], False, Command("list")),
        ("算了不要这个", [], True, Command("discard")),
        ("你好，你是谁", ["挥手"], False, None),
        ("今天天气怎么样", [], False, None),
    ],
)
def test_parse(said, library, draft, expected) -> None:
    assert parse(said, library, draft) == expected


def test_runner_record_save_play_and_stop(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    watcher = WatchRunner(tmp_path, command=python_command("print('录好了')"))
    runner = CommandRunner(arm, teacher, watcher)
    assert "空" in runner.run(Command("list"))
    assert "3 秒后" in runner.run(Command("record"))
    while watcher.running:
        time.sleep(0.01)
    wave = [HandSample(i / 30, 0.05 * math.sin(2 * math.pi * i / 30), 0.0, 0.0) for i in range(60)]
    teacher.learn_from_watching("新动作", wave, 0.9, draft=True)
    assert "回放" in runner.run(Command("play_draft"))
    while runner.moving:
        time.sleep(0.01)
    assert runner.last_error is None
    assert "挥手" in runner.run(Command("save", "挥手"))
    assert runner.run(Command("play", "挥手")).startswith("好")
    assert "停止" in runner.run(Command("stop"))
    while runner.moving:
        time.sleep(0.01)
    assert arm.stopped
    arm.disconnect()


def _client(calls, tool=None, args=None, content="你好。"):
    def create(**kwargs):
        calls.append(kwargs)
        tool_calls = None
        if tool and kwargs.get("tools"):
            tool_calls = [SimpleNamespace(function=SimpleNamespace(name=tool, arguments=args))]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_voice_service_understands_with_one_forced_tool_call() -> None:
    calls = []
    args = '{"say": "好，点点头。", "keyframes": [{"wrist_flex": 20, "seconds": 0.4}]}'
    service = VoiceService(load_settings("config.toml").llm, client=_client(calls, "perform_motion", args))
    assert service.transcribe(b"RIFF" + b"\0" * 60) == "你好。"
    intent = service.understand("點個頭", ["挥手"], False)
    assert intent.tool == "perform_motion" and intent.say == "好，点点头。"
    assert intent.args["keyframes"][0]["wrist_flex"] == 20
    assert calls[0]["model"] == "qwen3-asr-flash"
    assert calls[1]["model"] == "qwen-flash" and calls[1]["tool_choice"] == "required"
    assert "挥手" in calls[1]["messages"][0]["content"]
    assert service.look("这是什么", b"jpeg") == "你好。"
    assert calls[2]["model"] == "qwen3.8-omni-flash"


def test_compose_motion_caps_offsets_and_returns_home() -> None:
    from jarvis.robot.commands import compose_motion
    from jarvis.robot.robot import JOINTS

    start = {joint: 0.0 for joint in JOINTS}
    frames = compose_motion(
        [{"wrist_flex": 90, "seconds": 0.5}, {"shoulder_pan": -10, "seconds": 0.5}],
        start,
        lambda joint, degrees: degrees,
        lambda joint, value: value,
    )
    assert max(frame["wrist_flex"] for frame in frames) == pytest.approx(35.0)
    assert min(frame["shoulder_pan"] for frame in frames) == pytest.approx(-10.0)
    assert frames[0] == start and frames[-1] == start
    with pytest.raises(Exception, match="太长"):
        compose_motion([{"wrist_flex": 5, "seconds": 4}] * 5, start, lambda j, d: d, lambda j, v: v)


def test_voice_endpoint_runs_commands_without_a_model(monkeypatch, tmp_path: Path) -> None:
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
        reply = client.post("/api/voice", data={"text": "你会什么"}).json()
        assert reply["command"] == "list" and "空" in reply["reply"]
        stop = client.post("/api/voice", data={"text": "停"}).json()
        assert stop["command"] == "stop"
        chat = client.post("/api/voice", data={"text": "你好"}).json()
        assert chat["command"] is None and chat["reply"]
        assert client.get("/api/voice/state").json()["ready"] is False


def test_move_stays_at_the_new_pose(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    runner = CommandRunner(arm, teacher, WatchRunner(tmp_path, command=python_command("pass")))
    before = arm.positions()["shoulder_pan"]
    runner.move({"shoulder_pan": 20})
    while runner.moving:
        time.sleep(0.01)
    assert runner.last_error is None
    after = arm.positions()["shoulder_pan"]
    assert after - before == pytest.approx(arm.to_units("shoulder_pan", 20), abs=0.5)
    assert teacher.status()["draft"] is None
    arm.disconnect()


def test_go_home_undoes_moves(tmp_path: Path) -> None:
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    runner = CommandRunner(arm, teacher, WatchRunner(tmp_path, command=python_command("pass")))
    start = arm.positions()

    def wait():
        while runner.moving:
            time.sleep(0.01)

    runner.move({"shoulder_pan": 20})
    wait()
    runner.move({"wrist_flex": -15})
    wait()
    assert set(runner.offsets_from_home()) == {"shoulder_pan", "wrist_flex"}
    runner.go_home()
    wait()
    assert runner.offsets_from_home() == {}
    assert arm.positions()["shoulder_pan"] == pytest.approx(start["shoulder_pan"], abs=0.5)
    arm.disconnect()


def test_look_where_pointing_needs_a_pointing_hand(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from jarvis.robot import server
    from jarvis.robot.voice import Intent

    config = tmp_path / "server.toml"
    config.write_text(
        '[robot]\nbackend = "mock"\nposes_file = "poses.json"\nskills_file = "skills.json"\n'
        '[camera]\nbackend = "demo"\n[llm]\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_CONFIG", str(config))
    looked = []
    monkeypatch.setattr(server, "follow_pointing", lambda root: {"pointing_frames": 0})
    with TestClient(server.app) as client:
        runtime = client.app.state.runtime
        runtime.voice = SimpleNamespace(
            look=lambda q, jpeg: looked.append(q) or "桌上有一个红色方块。",
            remember=lambda a, b: None,
        )
        reply, _ = server._act(runtime, Intent("look_where_pointing", "我看看", {}))
        assert "没看到" in reply and not looked
        monkeypatch.setattr(server, "follow_pointing", lambda root: {"pointing_frames": 12, "steps": 3})
        reply, kind = server._act(runtime, Intent("look_where_pointing", "我看看", {}))
        assert reply == "桌上有一个红色方块。" and kind == "look" and looked
