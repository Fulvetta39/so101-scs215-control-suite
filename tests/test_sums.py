from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from jarvis.robot.config import load_settings
from jarvis.robot.see_act import SeeActLoop, is_pointing_task
from jarvis.robot.sums import keep_sum, with_sum
from jarvis.robot.voice import VoiceService

ASK = "我兩隻手臂的數字相加是多少"


@pytest.mark.parametrize("answer, expected", [
    ("你左手比了 4，右手比了 2。", "你左手比了 4，右手比了 2，加起来是 6。"),
    ("你左手比了 2，右手也比了 2。", "你左手比了 2，右手也比了 2，加起来是 4。"),
    ("你左手比的是三，右手比的是五", "你左手比的是三，右手比的是五，加起来是 8。"),
    ("一只手比了4，另一只手比了2。", "一只手比了4，另一只手比了2，加起来是 6。"),
    ("你两只手都比了 2。", "你两只手都比了 2，加起来是 4。"),
    ("你左手比了 4，右手比了 2，加起来是 7。", "你左手比了 4，右手比了 2，加起来是 6。"),
    ("你左手比了 4，右手比了 2，加起来一共是 6。", "你左手比了 4，右手比了 2，加起来一共是 6。"),
    ("我只看到你的左手，比了 4。", "我只看到你的左手，比了 4。"),
    ("没看到你的手。", "没看到你的手。"),
])
def test_the_total_is_always_there_and_right(answer, expected) -> None:
    assert with_sum(ASK, answer) == expected


def test_no_total_unless_asked() -> None:
    assert with_sum("我两只手比的数字几", "你左手比了 4，右手比了 2。") == "你左手比了 4，右手比了 2。"


def _client(tool, args):
    call = SimpleNamespace(id="1", function=SimpleNamespace(name=tool, arguments=json.dumps(args)))
    message = SimpleNamespace(content="", tool_calls=[call])
    create = lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=message)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_the_router_may_not_drop_the_adding() -> None:
    service = VoiceService(load_settings("config.toml").llm, client=_client("see_and_act", {"say": "我看看", "task": "我手指比的数字几"}))
    task = service.understand("看一下我兩隻手無比的數字相加起來是多少", [], False).args["task"]
    assert task == "我手指比的数字几，加起来是多少"
    assert keep_sum("我比的数字几", "我比的数字几") == "我比的数字几"
    assert keep_sum(ASK, ASK) == ASK


def test_the_camera_loop_adds_the_total() -> None:
    loop = SeeActLoop(_client("finish", {"say": "你左手比了 2，右手也比了 2。"}), "vl", frame=lambda: b"jpg",
                      pose=lambda: "", move=lambda _: None, stopped=lambda: False, settle_s=0)
    assert loop.run(ASK).endswith("加起来是 4。")


def test_adding_fingers_is_not_pointing() -> None:
    assert not is_pointing_task("我手指加起来是几")
    assert is_pointing_task("看看我手指的方向桌上有什么")
