from pathlib import Path

from jarvis.robot.camera import CameraService
from jarvis.robot.config import load_settings
from jarvis.robot.robot import ArmController
from jarvis.robot.tools import ArmToolbox


def test_toolbox_moves_and_reports_refresh() -> None:
    settings = load_settings("config.toml")
    settings.camera.backend = "demo"
    arm = ArmController(settings.robot)
    camera = CameraService(settings.camera)
    arm.connect()
    camera.start()
    try:
        toolbox = ArmToolbox(arm, camera, max_turn_motion_degrees=30)
        toolbox.begin_turn()
        result = toolbox.execute("move_joint", {"joint": "elbow_flex", "delta_degrees": 3})
        assert result["ok"] is True
        assert result["refresh_image"] is True
        assert toolbox.events[-1].tool == "move_joint"
    finally:
        camera.stop()
        arm.disconnect()


def test_toolbox_rejects_cumulative_motion() -> None:
    settings = load_settings("config.toml")
    settings.camera.backend = "demo"
    arm = ArmController(settings.robot)
    camera = CameraService(settings.camera)
    arm.connect()
    camera.start()
    try:
        toolbox = ArmToolbox(arm, camera, max_turn_motion_degrees=5)
        toolbox.begin_turn()
        first = toolbox.execute("move_joint", {"joint": "elbow_flex", "delta_degrees": 4})
        second = toolbox.execute("move_joint", {"joint": "elbow_flex", "delta_degrees": 4})
        assert first["ok"] is True
        assert second["ok"] is False
        assert "累计动作" in second["message"]
    finally:
        camera.stop()
        arm.disconnect()



def test_toolbox_action_library(tmp_path) -> None:
    import math

    import pytest

    from jarvis.robot.camera import CameraService
    from jarvis.robot.config import load_settings
    from jarvis.robot.imitation import HandSample
    from jarvis.robot.robot import ArmController, RobotError
    from jarvis.robot.skills import SkillStore, SkillTeacher
    from jarvis.robot.tools import ArmToolbox
    from jarvis.robot.watcher import WatchRunner, python_command

    settings = load_settings("config.toml")
    settings.camera.backend = "demo"
    arm = ArmController(settings.robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    watcher = WatchRunner(tmp_path, command=python_command("print('录好了')"))
    box = ArmToolbox(arm, CameraService(settings.camera), 30, teacher, watcher)

    assert box.execute("list_actions", {})["actions"] == []
    started = box.execute("record_new_action", {})
    assert started["ok"], started
    while watcher.running:
        pass
    wave = [HandSample(i / 30, 0.05 * math.sin(2 * math.pi * i / 30), 0.0, 0.0) for i in range(60)]
    teacher.learn_from_watching("新动作", wave, 0.9, draft=True)
    assert box.execute("list_actions", {})["has_unsaved_recording"] is True
    assert box.execute("play_new_action", {})["ok"]
    assert box.execute("save_new_action", {"name": "挥手"})["ok"]
    assert box.execute("play_action", {"name": "挥手"})["ok"]
    missing = box.execute("play_action", {"name": "跳舞"})
    assert not missing["ok"] and "没有" in missing["message"]
    assert [e.tool for e in box.events][-1] == "play_action"
    arm.disconnect()


def test_library_tools_are_declared() -> None:
    from jarvis.robot.prompts import tool_definitions
    from jarvis.robot.tools import LIBRARY_TOOLS

    names = {tool["function"]["name"] for tool in tool_definitions()}
    assert LIBRARY_TOOLS <= names


def test_placeholder_key_is_not_a_key(monkeypatch) -> None:
    import pytest

    from jarvis.robot.config import load_settings
    from jarvis.robot.qwen_agent import AgentError, QwenRobotAgent

    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-your-api-key")
    settings = load_settings("config.toml")
    with pytest.raises(AgentError, match="API Key"):
        QwenRobotAgent(settings.llm, None, None, 30)
