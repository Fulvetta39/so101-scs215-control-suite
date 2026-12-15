import time
from pathlib import Path

import pytest

from jarvis.robot.robot import RobotError
from jarvis.robot.watcher import WatchRunner, python_command

FAKE = (
    "import sys\n"
    "print('INFO: noise')\n"
    "print('3…', flush=True)\n"
    "print('学习的手臂：右臂', flush=True)\n"
    "print('看会了手臂动作“' + sys.argv[2] + '”，时长 5.0 秒。', flush=True)\n"
)


def wait_done(runner: WatchRunner) -> dict:
    for _ in range(100):
        status = runner.status()
        if not status["running"] and status["result"]:
            return status
        time.sleep(0.05)
    raise AssertionError("watcher did not finish")


def test_watch_runner_reports_result_and_hides_noise(tmp_path: Path) -> None:
    runner = WatchRunner(tmp_path, command=python_command(FAKE))
    runner.start("抬手", "arm")
    status = wait_done(runner)
    assert status["result"] == "看会了手臂动作“抬手”，时长 5.0 秒。"
    assert all(not line.startswith("INFO") for line in status["lines"])
    with pytest.raises(RobotError):
        runner.start("x", "dance")


def test_watch_runner_one_at_a_time_and_failure(tmp_path: Path) -> None:
    slow = WatchRunner(tmp_path, command=python_command("import time; time.sleep(1)"))
    slow.start("a", "hand")
    with pytest.raises(RobotError, match="正在观察"):
        slow.start("b", "hand")
    slow.stop()
    failing = WatchRunner(tmp_path, command=python_command("import sys; print('boom'); sys.exit(2)"))
    failing.start("a", "hand")
    assert "异常退出" in wait_done(failing)["result"]


def test_watch_endpoint(monkeypatch, tmp_path: Path) -> None:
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
        client.app.state.runtime.watcher = WatchRunner(tmp_path, command=python_command(FAKE))
        started = client.post("/api/skills/watch", json={"name": "抬手", "mode": "arm"})
        assert started.status_code == 200, started.text
        for _ in range(100):
            state = client.get("/api/skills/watch").json()
            if state["result"]:
                break
            time.sleep(0.05)
        assert state["result"].startswith("看会了")
        bad = client.post("/api/skills/watch", json={"name": "x", "mode": "dance"})
        assert bad.status_code == 422


def test_choose_kind_prefers_moving_arm_then_hand() -> None:
    from jarvis.perception.watch import choose_kind

    assert choose_kind(100, arm_seen=90, arm_motion=60.0, hand_seen=90) == "arm"
    assert choose_kind(100, arm_seen=90, arm_motion=5.0, hand_seen=80) == "hand"
    assert choose_kind(100, arm_seen=10, arm_motion=90.0, hand_seen=50) == "hand"
    assert choose_kind(100, arm_seen=70, arm_motion=5.0, hand_seen=10) == "arm"
    assert choose_kind(100, arm_seen=10, arm_motion=0.0, hand_seen=10) is None


def test_draft_play_save_discard(tmp_path: Path) -> None:
    import math

    from jarvis.robot.config import load_settings
    from jarvis.robot.imitation import HandSample
    from jarvis.robot.robot import ArmController
    from jarvis.robot.skills import SkillStore, SkillTeacher

    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    wave = [HandSample(i / 30, 0.05 * math.sin(2 * math.pi * i / 30), 0.0, 0.0) for i in range(90)]
    with pytest.raises(RobotError, match="还没有"):
        teacher.play_draft()
    result = teacher.learn_from_watching("新动作", wave, 0.9, draft=True)
    assert "还没保存" in result["message"] and teacher.store.names() == []
    assert teacher.status()["draft"]["kind"] == "hand"
    assert teacher.play_draft(1.0)["ok"]
    teacher.save_draft("挥手")
    assert teacher.store.names() == ["挥手"] and teacher.status()["draft"] is None
    teacher.learn_from_watching("新动作", wave, 0.9, draft=True)
    with pytest.raises(RobotError, match="已经有"):
        teacher.save_draft("挥手")
    teacher.discard_draft()
    assert teacher.status()["draft"] is None
    arm.disconnect()
