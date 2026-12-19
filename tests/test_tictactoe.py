from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from jarvis.robot import tictactoe as ttt
from jarvis.robot.config import RobotSettings
from jarvis.robot.robot import JOINTS, ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher
from jarvis.robot.tictactoe import BoardMap, Geometry, TicTacToe, best_move, ink, new_marks, winner

# Steps per joint of the real calibration file, 300 degrees per 1024 steps.
SPAN = {"shoulder_pan": 715, "shoulder_lift": 569, "elbow_flex": 517, "wrist_flex": 629, "wrist_roll": 595, "gripper": 391}
PIXELS = [[0.25, 0.2], [0.75, 0.22], [0.8, 0.8], [0.2, 0.78]]


def to_degrees(joint, units):
    return units * SPAN[joint] / 200 * 300 / 1024


def corner_poses(true: Geometry, size=0.12, x=0.20, z=0.02):
    """Four corners of a flat square board in front of the arm."""
    seed = {"shoulder_pan": 0.0, "shoulder_lift": 20.0, "elbow_flex": 30.0, "wrist_flex": 30.0, "wrist_roll": -81.0, "gripper": 4.0}
    points = [(x + size, size / 2), (x + size, -size / 2), (x, -size / 2), (x, size / 2)]
    return [true.solve(np.array([px, py, z, 1.0]), seed) for px, py in points], points


def test_perfect_play_never_loses() -> None:
    def explore(board):
        for i in [i for i in range(9) if not board[i]]:
            b = [*board[:i], "O", *board[i + 1 :]]
            assert winner(b) is None, b
            if not all(b):
                mine = best_move(b)
                b[mine] = "X"
                if winner(b) is None and not all(b):
                    explore(b)

    explore([""] * 9)
    opening = [""] * 9
    opening[best_move(opening)] = "X"
    explore(opening)


def test_takes_the_win_before_blocking() -> None:
    assert best_move(["X", "X", "", "O", "O", "", "", "", ""]) == 2


def test_points_between_corners_are_right_even_with_wrong_zeros_and_pen_length(monkeypatch) -> None:
    assumed = Geometry(to_degrees)
    real = Geometry(to_degrees)
    # The real arm: zeros off by some degrees and a pen 2 cm longer than assumed.
    off = {"shoulder_pan": 4.0, "shoulder_lift": 4.0, "elbow_flex": -4.0, "wrist_flex": 5.0}
    real.tip = lambda pose: _tip_with(pose, off, (0.25, 0.01))
    corners, points = corner_poses(real)
    board = BoardMap(corners, assumed)
    board.check()
    worst_xy = worst_z = 0.0
    for u in np.linspace(0, 1, 7):
        for v in np.linspace(0, 1, 7):
            got = real.tip(board.pose(u, v, 0.0)) * 1000
            w = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
            want = [sum(k * p[a] for k, p in zip(w, points)) * 1000 for a in (0, 1)]
            worst_xy = max(worst_xy, float(np.hypot(got[0] - want[0], got[1] - want[1])))
            worst_z = max(worst_z, abs(float(got[2]) - 20))
    assert worst_xy < 3.0 and worst_z < 1.5, (worst_xy, worst_z)
    lifted = real.tip(board.pose(0.5, 0.5, 25.0))[2] - real.tip(board.pose(0.5, 0.5, 0.0))[2]
    assert 0.022 < lifted < 0.028


def _tip_with(pose, off, tool):
    old = ttt.TOOL
    ttt.TOOL = tool
    try:
        return Geometry(to_degrees).tip({j: v + off.get(j, 0.0) for j, v in pose.items()})
    finally:
        ttt.TOOL = old


def test_pen_stays_lifted_between_strokes_and_never_goes_below_the_set_height() -> None:
    geometry = Geometry(to_degrees)
    board = BoardMap(corner_poses(geometry)[0], geometry)
    heights = [geometry.tip(f)[2] * 1000 - 20 for f in board.strokes(ttt.cross(0), 2.0)]
    assert min(heights) == pytest.approx(2.0, abs=0.1)
    assert heights[0] == pytest.approx(27.0, abs=0.1) and heights[-1] == pytest.approx(27.0, abs=0.1)


def paper(circles=(), crosses=(), shadow=True) -> bytes:
    """What the camera sees: a board in perspective, hand-drawn marks, uneven light."""
    n = 600
    flat = np.full((n, n), 225, np.uint8)
    for k in (200, 400):
        cv2.line(flat, (k, 5), (k, n - 5), 60, 5)
        cv2.line(flat, (5, k), (n - 5, k), 60, 5)
    for cell in circles:
        cv2.circle(flat, (cell % 3 * 200 + 105, cell // 3 * 200 + 95), 55, 70, 4)
    for cell in crosses:
        x, y = cell % 3 * 200, cell // 3 * 200
        cv2.line(flat, (x + 45, y + 45), (x + 155, y + 155), 70, 4)
        cv2.line(flat, (x + 155, y + 45), (x + 45, y + 155), 70, 4)
    target = np.float32([[x * 800, y * 480] for x, y in PIXELS])
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), target)
    image = cv2.warpPerspective(flat, matrix, (800, 480), borderValue=200).astype(np.float32)
    if shadow:
        image *= np.linspace(0.6, 1.0, 800)[None, :]
    image += np.random.default_rng(1).normal(0, 3, image.shape)
    return cv2.imencode(".jpg", np.clip(image, 0, 255).astype(np.uint8))[1].tobytes()


def test_reads_every_cell_and_ignores_grid_shadow_and_a_small_camera_shift() -> None:
    empty = ink(paper(), PIXELS)
    assert max(empty) < ttt.INK_ADDED
    shifted = [[x + 0.006, y - 0.008] for x, y in PIXELS]
    for cell in range(9):
        assert new_marks(empty, ink(paper([cell]), shifted), [""] * 9) == [cell]


@pytest.fixture
def game(tmp_path: Path):
    arm = ArmController(RobotSettings(poses_file=tmp_path / "poses.json"))
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    g = TicTacToe(arm, teacher, lambda: g.seen(), tmp_path / "ttt.json", settle_s=0.0)
    g.circles, g.crosses, g.drawn = [], [], []
    g.seen = lambda: paper(g.circles, g.crosses)
    send = arm.backend.send_positions

    def pinched(positions):  # a pen keeps the jaws 4% open
        if "gripper" in positions:
            positions = {**positions, "gripper": max(4.0, positions["gripper"])}
        return send(positions)

    arm.backend.send_positions = pinched
    yield g
    arm.disconnect()


def calibrate(g: TicTacToe, monkeypatch) -> None:
    corners, _ = corner_poses(g._geometry())
    spots = [*corners, {**corners[0], "shoulder_lift": corners[0]["shoulder_lift"] - 15}]
    g.arm.start_guiding()
    for what, spot in zip(("0", "1", "2", "3", "look"), spots):
        monkeypatch.setattr(g.arm, "guided_positions", lambda spot=spot: dict(spot))
        g.teach(what)
    g.arm.finish_guiding()
    g.set_image(PIXELS)


def test_needs_calibration_first(game) -> None:
    with pytest.raises(RobotError, match="四个角"):
        game.start(True, lambda _t: None)


def test_guiding_blocks_motion_and_calibration_survives_a_restart(game, monkeypatch) -> None:
    game.arm.start_guiding()
    with pytest.raises(RobotError):
        game.arm.move_joints({"shoulder_pan": 5.0})
    game.arm.finish_guiding()
    calibrate(game, monkeypatch)
    again = TicTacToe(game.arm, game.teacher, game.frame, game.path)
    assert again.missing() is None and again.trim_mm == ttt.START_CLEARANCE_MM


def test_height_is_lowered_one_millimetre_at_a_time_and_bounded(game) -> None:
    assert game.adjust(-5) == ttt.START_CLEARANCE_MM - 1
    for _ in range(40):
        game.adjust(-1)
    assert game.trim_mm == ttt.MIN_TRIM_MM


def test_draws_on_the_mock_arm_with_the_pen_held(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    sent = []
    send = game.arm.backend.send_positions
    game.arm.backend.send_positions = lambda p: (sent.append(p), send(p))[1]
    game.draw(ttt.cross(4))
    strokes = [p for p in sent if set(p) == set(JOINTS)]
    assert {p["gripper"] for p in strokes} == {game.arm.grip_goal}
    final = game.arm.positions()
    assert all(final[j] == pytest.approx(game.look[j], abs=0.01) for j in JOINTS if j != "gripper")


def test_plays_a_whole_game(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", lambda frames: None)
    strokes = []

    def draw(lines, extra_mm=0.0):
        strokes.append(lines)
        if len(lines) == 2:
            game.crosses.append(next(c for c in range(9) if ttt.cross(c) == lines))

    monkeypatch.setattr(game, "draw", draw)
    quiet = lambda _t: None
    assert "该你了" in game.start(True, quiet)
    assert "没看到新画的圈" in game.human_moved(quiet)  # nothing drawn yet
    said = ""
    while game.playing:  # the person always takes the last free cell
        game.circles.append([i for i in range(9) if not game.board[i]][-1])
        said = game.human_moved(quiet)
    assert "我赢了" in said
    assert len(strokes[-1]) == 1  # the line through three
    assert "没有在下棋" in game.human_moved(quiet)


def test_a_used_board_is_refused(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", lambda frames: None)
    game.circles.append(3)
    assert "换一张空棋盘" in game.start(False, lambda _t: None)
    assert not game.playing


def test_page_and_voice_reach_the_game(monkeypatch, tmp_path: Path) -> None:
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
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    with TestClient(server.app) as client:
        runtime = client.app.state.runtime
        assert client.get("/tictactoe").status_code == 200
        with pytest.raises(RobotError, match="井字棋页面"):
            server._act(runtime, Intent("play_tictactoe", "", {"first": "user"}))
        refused = client.post("/api/tictactoe/corner", json={"corner": 0})
        assert refused.status_code == 409 and "放松手臂" in refused.json()["detail"]
        monkeypatch.setattr(runtime.arm, "grip_goal", 0.0)
        assert client.post("/api/tictactoe/relax", json={}).json()["guiding"]
        assert server._busy(runtime)
        corners, _ = corner_poses(runtime.game._geometry())
        for k, pose in enumerate([*corners, corners[0]]):
            monkeypatch.setattr(runtime.arm, "guided_positions", lambda pose=pose: dict(pose))
            action = "corner" if k < 4 else "look"
            assert client.post(f"/api/tictactoe/{action}", json={"corner": min(k, 3)}).status_code == 200
        client.post("/api/tictactoe/hold", json={})
        assert client.post("/api/tictactoe/image", json={"points": PIXELS}).json()["ready"]
        runtime.game.frame, runtime.game.settle_s = paper, 0.0
        monkeypatch.setattr(runtime.game, "_play", lambda frames: None)
        assert server._act(runtime, Intent("play_tictactoe", "", {"first": "user"}))[1] == "see_act"
        runtime.see_act._thread.join(timeout=20)
        state = client.get("/api/tictactoe").json()
        assert state["playing"] and "你先下" in state["run"]["lines"][-1]["text"]
