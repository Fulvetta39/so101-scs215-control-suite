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


def test_voice_service_uses_asr_and_chat_models() -> None:
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="你好。"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    service = VoiceService(load_settings("config.toml").llm, client=client)
    assert service.transcribe(b"RIFF" + b"\0" * 60) == "你好。"
    assert service.chat("你好", ["挥手"]) == "你好。"
    assert calls[0]["model"] == "qwen3-asr-flash"
    assert calls[1]["model"] == "qwen-flash"
    assert "挥手" in calls[1]["messages"][0]["content"]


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
