from __future__ import annotations

import pytest

from jarvis.robot.voice import game_tool


@pytest.mark.parametrize("text, tool, expected, first", [
    ("下井字棋", "draw_tictactoe_board", "play_tictactoe", "user"),
    ("棋盘我画好了", "draw_tictactoe_board", "play_tictactoe", "user"),
    ("我已經畫好了，你先下", "tictactoe_moved", "play_tictactoe", "me"),
    ("我已经画好了，你先下", "draw_tictactoe_board", "play_tictactoe", "me"),
    ("你先", "play_tictactoe", "play_tictactoe", "me"),
    ("帮我画个棋盘", "draw_tictactoe_board", "draw_tictactoe_board", None),
    ("畫一個井字棋棋盤", "draw_tictactoe_board", "draw_tictactoe_board", None),
    ("我下好了", "tictactoe_moved", "tictactoe_moved", None),
])
def test_game_steps_follow_what_was_said(text, tool, expected, first) -> None:
    got, args = game_tool(text, tool, {})
    assert got == expected and args.get("first") == first


def test_other_tools_are_left_alone() -> None:
    assert game_tool("你先抬头", "move", {"a": 1}) == ("move", {"a": 1})
    assert game_tool("我先下，我画完了", "play_tictactoe", {"first": "user"}) == ("play_tictactoe", {"first": "user"})
