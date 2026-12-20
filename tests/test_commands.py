import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from jarvis.robot.commands import Command, CommandRunner, parse
from jarvis.robot.config import load_settings
from jarvis.robot.imitation import HandSample
from jarvis.robot.robot import ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher
from jarvis.robot.voice import VoiceService
from jarvis.robot.watcher import WatchRunner, python_command


@pytest.mark.parametrize(
    "said, library, draft, expected",
    [
        ("停。", [], False, Command("stop")),
        ("别动！", ["挥手"], True, Command("stop")),
        ("停止追踪吧", [], False, Command("unfollow")),
        ("停止追蹤吧", [], False, Command("unfollow")),
        ("停止人脸追踪", [], False, Command("unfollow")),
        ("别跟着我了", [], False, Command("unfollow")),
        ("不要看著我了。", [], False, Command("unfollow")),
        ("停止追蹤面補", [], False, Command("unfollow")),  # 面部, misheard on 2026-12-20
        ("停止追踪我的面部", [], False, Command("unfollow")),
        ("停止面部追踪", [], False, Command("unfollow")),
        ("停止追中", [], False, Command("unfollow")),
        ("停止最终吧", [], False, Command("unfollow")),
        ("停止跟蹤我", [], False, Command("unfollow")),
        ("别再跟着我的脸动了", [], False, Command("unfollow")),
        ("别看我了", [], False, Command("unfollow")),
        ("停止", [], False, Command("stop")),
        ("停止動作", [], False, Command("stop")),
        ("停止移动", [], False, Command("stop")),
        ("停停停", [], False, Command("stop")),
        ("你先停一下", [], False, Command("stop")),
        ("快停下来", [], False, Command("stop")),
        ("停，别跟着我了", [], False, Command("stop")),
        ("停下！停止追踪", [], False, Command("stop")),
        ("不要停止追踪", [], False, None),
        ("跟着我", [], False, None),
        ("别看我手上，看桌上", [], False, None),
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
        [{"wrist_flex": 200, "seconds": 0.5}, {"shoulder_pan": -10, "seconds": 0.5}],
        start,
        lambda joint, degrees: degrees,
        lambda joint, value: value,
    )
    assert max(frame["wrist_flex"] for frame in frames) == pytest.approx(120.0)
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


def _runner(tmp_path: Path, face_home=None):
    arm = ArmController(load_settings("config.toml").robot)
    arm.connect()
    arm.poses = SimpleNamespace(load=lambda: {"face_home": face_home} if face_home else {})
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    return arm, CommandRunner(arm, teacher, WatchRunner(tmp_path, command=python_command("pass")))


def test_home_is_the_saved_pose_even_if_the_service_started_elsewhere(tmp_path: Path) -> None:
    # 2026-12-20: after a restart in the middle of something, "回到原位" went only there.
    arm, runner = _runner(tmp_path)
    home = arm.positions()
    runner.move_and_wait({"wrist_flex": 30, "shoulder_pan": 15})
    arm, runner = arm, CommandRunner(arm, runner.teacher, runner.watcher)  # restarted here
    arm.poses = SimpleNamespace(load=lambda: {"face_home": home})
    assert runner.offsets_from_home() == {"wrist_flex": 30, "shoulder_pan": 15}
    for _ in range(3):
        runner.move_and_wait({"wrist_flex": 5})
    runner.go_home(["wrist_flex"])
    runner._wait()
    assert runner.offsets_from_home() == {"shoulder_pan": 15}
    runner.go_home()
    runner._wait()
    assert runner.offsets_from_home() == {}
    arm.disconnect()


def test_go_back_undoes_one_command_at_a_time(tmp_path: Path) -> None:
    arm, runner = _runner(tmp_path)
    for moves in ([{"shoulder_pan": 20}], [{"wrist_flex": 10}, {"wrist_flex": 10}, {"elbow_flex": 10}]):
        runner.mark()  # one command, however many moves it takes
        for offsets in moves:
            runner.move_and_wait(offsets)
    runner.mark()  # a command that did not move the arm
    assert runner.go_back(["wrist_flex"])
    runner._wait()
    assert runner.offsets_from_home() == {"shoulder_pan": 20, "elbow_flex": 10}
    assert runner.go_back()
    runner._wait()
    assert runner.offsets_from_home() == {}
    assert not runner.go_back()
    arm.disconnect()


def _fake_vision(calls):
    """A client whose replies are scripted tool calls, recording what it was sent."""
    script = iter(calls)
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        name, args = next(script)
        call = SimpleNamespace(id=f"c{len(sent)}", function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), sent


def test_see_act_moves_then_answers() -> None:
    from jarvis.robot.see_act import SeeActLoop

    client, sent = _fake_vision([
        ("move", {"say": "我往你指的右边看", "turn_right": 40, "look_down": 30}),
        ("move", {"say": "再低一点", "look_down": 15}),
        ("finish", {"say": "桌上有一个红色方块。"}),
    ])
    moves = []
    loop = SeeActLoop(client, "vl", frame=lambda: b"jpg", pose=lambda: "pose", move=moves.append,
                      stopped=lambda: False, settle_s=0)
    assert loop.run("看看桌上有什么") == "桌上有一个红色方块。"
    assert moves == [{"shoulder_pan": 40.0, "wrist_flex": 30.0}, {"wrist_flex": 15.0}]
    images = sum(1 for m in sent[-1] if isinstance(m.get("content"), list)
                 for part in m["content"] if part.get("type") == "image_url")
    assert images == 2  # older frames are dropped
    assert [line["text"] for line in loop.snapshot()["lines"]] == ["我往你指的右边看", "再低一点"]


def test_see_act_stops_when_the_arm_is_stopped() -> None:
    from jarvis.robot.see_act import SeeActLoop

    client, _ = _fake_vision([("move", {"say": "转", "turn_right": 10})] * 3)
    stop = {"now": False}

    def move(offsets):
        stop["now"] = True

    loop = SeeActLoop(client, "vl", frame=lambda: b"jpg", pose=lambda: "pose", move=move,
                      stopped=lambda: stop["now"], settle_s=0)
    assert loop.run("找杯子") == "已经停下了。"


def test_see_and_act_intent_starts_the_loop(monkeypatch, tmp_path: Path) -> None:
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
    with TestClient(server.app) as client:
        runtime = client.app.state.runtime
        started = []
        runtime.voice = SimpleNamespace(remember=lambda a, b: None)
        runtime.see_act = SimpleNamespace(start=lambda task, on_done=None: started.append(task))
        reply, kind = server._act(runtime, Intent("see_and_act", "我看看", {"task": "看看我指的方向桌上有什么"}))
        assert (reply, kind) == ("我看看", "see_act") and started == ["看看我指的方向桌上有什么"]
        assert "离原位" in runtime.commands.pose_text()


def test_short_error_hides_driver_text() -> None:
    from jarvis.robot.commands import short_error

    raw = "回放中舵机通信失败，已停止并保持：Failed to read 'Present_Position' on id_=1 after 3 tries. [TxRxResult] There is no status packet!"
    assert short_error(raw) == "1 号舵机没有回应，机械臂已停下。"
    assert short_error("还在做上一个动作，请稍等。") == "还在做上一个动作，请稍等。"
    assert short_error(ValueError("Unexpected token in JSON at position 3")) == "出错了，已停下。"
    advice = "从旧姿势看，没找到棋盘。棋盘要有外框、完整露出来，手别挡着。挪一下纸再来一次，新姿势我记着。"
    assert short_error(RobotError(advice)) == advice


def test_directions_map_to_verified_signs() -> None:
    from jarvis.robot.see_act import directions_to_joints

    assert directions_to_joints({"look_down": 50, "turn_right": -20, "say": "x"}) == {
        "wrist_flex": 50.0,
        "shoulder_pan": -20.0,
    }


def test_aim_turns_toward_the_target() -> None:
    from jarvis.robot.see_act import aim_offsets

    offsets, _ = aim_offsets({"x": 750, "y": 500})  # face on the right half
    assert offsets["shoulder_pan"] > 0 and "wrist_flex" not in offsets
    offsets, _ = aim_offsets({"x": 500, "y": 900})  # below centre -> look down
    assert offsets["wrist_flex"] > 0
    offsets, note = aim_offsets({"x": 520, "y": 480})
    assert offsets == {} and "中央" in note


def test_see_act_aim_moves_then_finishes() -> None:
    from jarvis.robot.see_act import SeeActLoop

    client, sent = _fake_vision([
        ("aim", {"say": "把你的脸移到中间", "x": 780, "y": 500}),
        ("aim", {"say": "看一下", "x": 510, "y": 490}),
        ("finish", {"say": "好了，你在正中间。"}),
    ])
    moves = []
    loop = SeeActLoop(client, "vl", frame=lambda: b"jpg", pose=lambda: "pose", move=moves.append,
                      stopped=lambda: False, settle_s=0)
    assert loop.run("把我的脸放在画面中央") == "好了，你在正中间。"
    assert len(moves) == 1 and moves[0]["shoulder_pan"] > 0
    tool_results = [m["content"] for m in sent[-1] if m.get("role") == "tool"]
    assert "已经在画面中央" in tool_results[-1]


def test_follow_finger_uses_the_measured_direction() -> None:
    from jarvis.robot.see_act import SeeActLoop

    client, sent = _fake_vision([
        ("follow_finger", {"say": "顺着你的手指看", "degrees": 30}),
        ("follow_finger", {"say": "再往那边一点", "degrees": 10}),
        ("finish", {"say": "那边有一个杯子。"}),
    ])
    moves = []
    measured = iter([{"found": True, "dx": -0.8, "dy": 0.6}, {"found": False}])
    loop = SeeActLoop(client, "vl", frame=lambda: b"jpg", pose=lambda: "pose", move=moves.append,
                      stopped=lambda: False, pointing=lambda: next(measured), settle_s=0)
    assert loop.run("帮我看一下") == "那边有一个杯子。"
    assert moves[0]["shoulder_pan"] < 0 and moves[0]["wrist_flex"] > 0  # image left-down
    # Hand gone: the same direction goes on, at the same slope.
    assert moves[1]["wrist_flex"] / moves[1]["shoulder_pan"] == pytest.approx(
        moves[0]["wrist_flex"] / moves[0]["shoulder_pan"])


def test_turn_lands_on_the_line_the_finger_draws() -> None:
    from jarvis.robot.see_act import FLEX_DEG_PER_HEIGHT, PAN_DEG_PER_WIDTH, finger_offsets

    # Measured on the real arm 2026-12-20: nearly straight down, yet it turned 35 degrees sideways.
    for dx, dy, x, y in [(0.198, 0.98, 0.5, 0.4), (0.387, 0.922, 0.7, 0.5), (-0.254, 0.967, 0.3, 0.3), (0.9, -0.1, 0.4, 0.5)]:
        offsets, _ = finger_offsets((dx, dy), 35, (x, y))
        centre = (0.5 + offsets.get("shoulder_pan", 0) / PAN_DEG_PER_WIDTH, 0.5 + offsets.get("wrist_flex", 0) / FLEX_DEG_PER_HEIGHT)
        along = (centre[0] - x, centre[1] - y)
        assert along[0] * dy - along[1] * dx == pytest.approx(0, abs=0.04)  # on the line...
        assert along[0] * dx + along[1] * dy > 0.5  # ...and ahead of the fingertip
    assert finger_offsets((0.198, 0.98), 35, (0.5, 0.4))[0]["shoulder_pan"] < 15


def test_pointing_tasks_are_told_apart() -> None:
    from jarvis.robot.see_act import is_pointing_task

    assert is_pointing_task("看看我手指的这个方向桌上有什么")
    assert is_pointing_task("我指的地方有什么")
    assert not is_pointing_task("我手指比的数字几")


def test_hand_teach_then_name_it_by_voice(monkeypatch, tmp_path: Path) -> None:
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
    with TestClient(server.app) as client:
        runtime = client.app.state.runtime
        base = runtime.arm.positions()
        reply, kind = server._act(runtime, Intent("start_hand_teach", "我已经卸力了，请扶好我。", {}))
        assert kind == "teach" and runtime.teacher.teaching
        # Pretend the operator swung the base back and forth while teaching.
        with runtime.teacher._state_lock:
            runtime.teacher._frames = [
                {**base, "shoulder_pan": base["shoulder_pan"] + 10 * ((i % 20) / 20)} for i in range(60)
            ]
        reply, kind = server._act(runtime, Intent("save_new_action", "好", {"name": "打招呼"}))
        assert kind == "save" and "打招呼" in reply
        assert not runtime.teacher.teaching and "打招呼" in runtime.teacher.store.names()


def test_garbled_input_is_not_acted_on() -> None:
    from jarvis.robot.commands import looks_garbled

    assert looks_garbled("±ð¿´ÎÒÁË")
    assert looks_garbled("�����")
    assert not looks_garbled("别看我了")
    assert not looks_garbled("小贾，向左转20度")
    assert not looks_garbled("look at me")


@pytest.mark.parametrize("said", ["播放", "就剛剛", "就刚刚", "這是你剛才剛拍的呀", "播放刚才录的动作", "刚才那个"])
def test_just_recorded_motion_plays_without_asking(said) -> None:
    assert parse(said, [], True).kind == "play_draft"
    assert parse(said, [], False) is None


def test_other_sentences_about_just_now_go_to_the_model() -> None:
    for said in ("刚才你看到了什么", "刚刚为什么停了", "刚才的不要了吧", "刚才往左一点"):
        command = parse(said, [], True)
        assert command is None or command.kind != "play_draft", said


def test_low_voltage_is_named() -> None:
    from jarvis.robot.commands import short_error

    raw = "Failed to read 'Present_Position' on id_=1 after 3 tries. [RxPacketError] Input voltage error!"
    assert "供电电压太低" in short_error(raw)


def test_torque_off_reaches_every_joint_when_one_reports_a_fault() -> None:
    from jarvis.robot.robot import JOINTS, LeRobotArm, RobotError

    asked = []

    def disable(joints, num_retry=0):
        asked.extend(joints)
        if joints == ["shoulder_pan"]:
            raise RuntimeError("[RxPacketError] Input voltage error!")
        if joints == ["gripper"] and silent:
            raise ConnectionError("There is no status packet!")

    arm = LeRobotArm(SimpleNamespace())
    arm._robot = SimpleNamespace(bus=SimpleNamespace(disable_torque=disable))
    silent = False
    arm.hold()
    assert asked == list(JOINTS)
    silent = True
    with pytest.raises(RobotError, match="gripper"):
        arm.hold()
