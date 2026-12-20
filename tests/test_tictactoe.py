from __future__ import annotations

from pathlib import Path

import math

import cv2
import numpy as np
import pytest

from jarvis.robot import tictactoe as ttt
from jarvis.robot.config import RobotSettings
from jarvis.robot.robot import JOINTS, ArmController, RobotError
from jarvis.robot.skills import SkillStore, SkillTeacher
from jarvis.robot.tictactoe import Geometry, Sheet, TicTacToe, best_move, find_board, ink, new_marks, winner

# Steps per joint of the real calibration file, 300 degrees per 1024 steps.
SPAN = {"shoulder_pan": 715, "shoulder_lift": 569, "elbow_flex": 517, "wrist_flex": 629, "wrist_roll": 595, "gripper": 391}
# Where the camera sees the corners of the calibration sheet, and the sheet itself in mm.
PIXELS = [[0.12, 0.1], [0.88, 0.08], [0.97, 0.93], [0.04, 0.95]]
SHEET = [[0, 0], [297, 0], [297, 210], [0, 210]]
TO_SHEET = ttt._homography(PIXELS, SHEET)


def to_degrees(joint, units):
    return units * SPAN[joint] / 200 * 300 / 1024


def corner_poses(true: Geometry, x=0.14, z=0.0):
    """Four corners of an A4 sheet in front of the arm, the pen flatter when far."""
    seed = {"shoulder_pan": 0.0, "shoulder_lift": 20.0, "elbow_flex": 30.0, "wrist_flex": 30.0, "wrist_roll": -81.0, "gripper": 4.0}
    points = [(x + 0.21, 0.1485), (x + 0.21, -0.1485), (x, -0.1485), (x, 0.1485)]
    poses = [true.solve(np.array([px, py, z, 1.1 - 2.0 * (np.hypot(px, py) - 0.16)]), seed) for px, py in points]
    return poses, points


def board_at(x=150.0, y=105.0, side=100.0, turn=0.0):
    c, s = np.cos(np.radians(turn)) * side / 2, np.sin(np.radians(turn)) * side / 2
    return [[x - c + s, y - s - c], [x + c + s, y + s - c], [x + c - s, y + s + c], [x - c - s, y - s + c]]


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


def test_points_on_the_sheet_are_right_even_with_wrong_zeros_and_pen_length() -> None:
    # The real arm: zeros off by some degrees and a pen 2 cm longer than assumed.
    real = Geometry(to_degrees, (4.0, -4.0, 5.0, 0.02, 0.01))
    corners, points = corner_poses(real)
    sheet = Sheet(corners, to_degrees)
    assert sheet.width == pytest.approx(297, rel=0.12) and sheet.height == pytest.approx(210, rel=0.12)
    worst_xy = worst_z = 0.0
    for u in np.linspace(0, 1, 7):
        for v in np.linspace(0, 1, 7):
            got = real.tip(sheet.pose(u * sheet.width, v * sheet.height, 0.0)) * 1000
            w = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
            want = [sum(k * p[a] for k, p in zip(w, points)) * 1000 for a in (0, 1)]
            worst_xy = max(worst_xy, float(np.hypot(got[0] - want[0], got[1] - want[1])))
            worst_z = max(worst_z, abs(float(got[2])))
    assert worst_xy < 4.0 and worst_z < 3.0, (worst_xy, worst_z)
    lifted = real.tip(sheet.pose(150, 105, 25.0))[2] - real.tip(sheet.pose(150, 105, 0.0))[2]
    assert 0.022 < lifted < 0.028


def test_every_stroke_is_pulled_toward_the_arm_and_an_x_stays_in_its_cell() -> None:
    geometry = Geometry(to_degrees)
    sheet = Sheet(corner_poses(geometry)[0], to_degrees)
    for turn in (0, 20, 45, 80):
        board = board_at(turn=turn)
        for mark in [*ttt.GRID, *(ttt.centre(c) for c in range(9))]:
            tips = [geometry.tip(f) for f in sheet.strokes(board, [mark], 0.0)]
            down = [t for t in tips if t[2] < 0.004]
            runs = [[]]
            for a, b in zip(down, down[1:]):
                runs[-1].append(b)
                if np.hypot(*(b - a)[:2]) > 0.01:  # the pen was lifted in between
                    runs.append([])
            assert len([r for r in runs if len(r) > 5]) == (2 if len(mark) == 2 else 1)
            for run in (r for r in runs if len(r) > 5):
                assert np.hypot(*run[0][:2]) >= np.hypot(*run[-1][:2]) - 0.001
            if len(mark) == 2:
                middle = ttt._through(ttt._homography(ttt.UNIT, board), [mark])[0]
                centre = sheet._ground(*middle)
                assert max(np.hypot(*(t[:2] - centre)) for t in down) < 0.5 * 0.034


def test_pen_settles_then_lands_already_moving_toward_the_arm() -> None:
    geometry = Geometry(to_degrees)
    sheet = Sheet(corner_poses(geometry)[0], to_degrees)
    for cell in range(9):
        tips = [geometry.tip(f)[:3] for f in sheet.strokes(board_at(turn=20), ttt.cross(cell), 0.0)]
        landings = 0
        still = 0
        for a, b in zip(tips, tips[1:]):
            step = np.hypot(*b[:2]) - np.hypot(*a[:2])
            if np.linalg.norm(b - a) < 1e-5:
                still += 1
            elif b[2] < a[2] - 1e-4 and b[2] < 0.0095:  # coming down, near the paper
                assert step < -0.0001
                landings += still >= 10
                still = 0
            elif b[2] > a[2] + 1e-4 or b[2] > 0.0095:
                still = still if b[2] < a[2] - 1e-4 else 0
        assert landings == 2


def test_corners_that_are_not_a_sheet_are_refused() -> None:
    corners, _ = corner_poses(Geometry(to_degrees))
    with pytest.raises(RobotError, match="四个角"):
        Sheet([corners[0], corners[2], corners[1], corners[3]], to_degrees)


def test_pen_stays_lifted_between_strokes_and_never_goes_below_the_set_height() -> None:
    geometry = Geometry(to_degrees)
    sheet = Sheet(corner_poses(geometry)[0], to_degrees)
    heights = [geometry.tip(f)[2] * 1000 for f in sheet.strokes(board_at(turn=20), ttt.cross(0), 2.0)]
    assert min(heights) == pytest.approx(2.0, abs=0.3)
    assert heights[0] == pytest.approx(27.0, abs=0.3) and heights[-1] == pytest.approx(27.0, abs=0.3)


def paper(circles=(), crosses=(), board=None, shadow=True, whiskers=0, fade=1.0) -> bytes:
    """What the camera sees: paper on a brown desk with a hand-drawn framed board
    somewhere on it, hand-drawn marks, uneven light."""
    n = 600
    flat = np.full((n + 80, n + 80), 225, np.uint8)
    a, b = 40, 40 + n
    for k in (a, b):
        cv2.line(flat, (k, a - whiskers), (k, b + whiskers), 60, 5)
        cv2.line(flat, (a - whiskers, k), (b + whiskers, k), 60, 5)
    for k in (a + 200, a + 400):
        cv2.line(flat, (k, a), (k, b), 60, 5)
        cv2.line(flat, (a, k), (b, k), 60, 5)
    for cell in circles:
        cv2.circle(flat, (a + cell % 3 * 200 + 105, a + cell // 3 * 200 + 95), 55, 70, 4)
    for cell in crosses:
        x, y = a + cell % 3 * 200, a + cell // 3 * 200
        cv2.line(flat, (x + 45, y + 45), (x + 155, y + 155), 70, 4)
        cv2.line(flat, (x + 155, y + 45), (x + 45, y + 155), 70, 4)
    flat = (225 - (225.0 - flat) * fade).astype(np.uint8)  # a thin pen, a soft lens
    to_image = np.linalg.inv(TO_SHEET)
    scale = np.float64([800, 480])
    place = ttt._homography([[a, a], [b, a], [b, b], [a, b]], (ttt._through(to_image, board or board_at()) * scale).tolist())
    image = np.full((480, 800), 130, np.uint8)
    cv2.fillPoly(image, [np.int32(ttt._through(to_image, [[-8, -8], [305, -8], [305, 218], [-8, 218]]) * scale)], 225)
    drawn = cv2.warpPerspective(flat, place, (800, 480), borderValue=225)
    image = np.where(image > 200, drawn, image).astype(np.float32)
    if shadow:
        image *= np.linspace(0.6, 1.0, 800)[None, :]
    image += np.random.default_rng(1).normal(0, 3, image.shape)
    return cv2.imencode(".jpg", np.clip(image, 0, 255).astype(np.uint8))[1].tobytes()


BOARDS = [board_at(), board_at(90, 80, 110, 12), board_at(215, 130, 80, -35), board_at(150, 105, 140, 45), board_at(80, 140, 70, 5)]


@pytest.mark.parametrize("board", BOARDS)
def test_finds_the_board_wherever_it_lies_and_reads_every_cell(board) -> None:
    empty = find_board(paper(board=board, whiskers=12), TO_SHEET)
    assert empty is not None
    on_table = ttt._through(TO_SHEET, empty)
    for corner in board:  # the pen would go to the right place
        assert min(np.hypot(*(on_table - corner).T)) < 3.0
    before = ink(paper(board=board), empty)
    assert max(before) < ttt.INK_ADDED
    for cell in range(9):
        seen = paper([cell], board=board)
        now = ttt.same_order(find_board(seen, TO_SHEET), empty)
        marks = new_marks(before, ink(seen, now), [""] * 9)
        assert len(marks) == 1
        # ...and the mark is where the person drew it, not just "some cell"
        u, v = ttt.centre(marks[0])
        mine = ttt._through(ttt._homography(ttt.UNIT, ttt._through(TO_SHEET, now).tolist()), [[u, v]])[0]
        u, v = ttt.centre(cell)
        theirs = ttt._through(ttt._homography(ttt.UNIT, board), [[u, v]])[0]
        assert np.hypot(*(mine - theirs)) < 5


def test_cells_keep_their_numbers_when_the_paper_moves() -> None:
    before = find_board(paper([0], board=board_at(130, 100, 100, 5)), TO_SHEET)
    after = ttt.same_order(find_board(paper([0], board=board_at(160, 110, 100, 25)), TO_SHEET), before)
    was = int(np.argmax(ink(paper([0], board=board_at(130, 100, 100, 5)), before)))
    assert int(np.argmax(ink(paper([0], board=board_at(160, 110, 100, 25)), after))) == was


def test_thin_faint_lines_are_seen() -> None:
    corners = find_board(paper(fade=0.28), TO_SHEET)
    assert corners is not None
    before = ink(paper(fade=0.28), corners)
    assert max(before) < ttt.INK_ADDED / 2
    assert len(new_marks(before, ink(paper([4], fade=0.28), corners), [""] * 9)) == 1


def test_no_board_means_none_not_a_guess() -> None:
    blank = cv2.imencode(".jpg", np.full((480, 800), 220, np.uint8))[1].tobytes()
    assert find_board(blank, TO_SHEET) is None
    frame = np.full((480, 800), 220, np.uint8)
    cv2.rectangle(frame, (250, 120), (500, 360), 60, 4)  # a box without cells
    assert find_board(cv2.imencode(".jpg", frame)[1].tobytes(), TO_SHEET) is None


def test_the_first_real_calibration_is_a_small_sheet() -> None:
    # Corners Noct taught on the real arm, 2026-12-20; only A4 was accepted then.
    taught = [(-29.5, -43.4, 69.4, 53.3), (27.6, -52.2, 71.0, 60.9), (16.4, 29.0, -5.2, 52.0), (-15.8, 32.5, -9.9, 52.3)]
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
    sheet = Sheet([{**dict(zip(names, q)), "wrist_roll": -80.5, "gripper": 3.5} for q in taught], to_degrees)
    assert 140 < sheet.width < 190 and 105 < sheet.height < 150


@pytest.fixture
def game(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(ttt, "GRIPPER", [[2.0, 2.0], [2.1, 2.0], [2.0, 2.1]])  # not in the test pictures
    arm = ArmController(RobotSettings(poses_file=tmp_path / "poses.json"))
    arm.settings.joint_limits["shoulder_lift"] = (-100.0, 100.0)  # as on the real arm
    arm.connect()
    teacher = SkillTeacher(arm, SkillStore(tmp_path / "skills.json"))
    g = TicTacToe(arm, teacher, lambda: g.seen(), tmp_path / "ttt.json", settle_s=0.0)
    g.circles, g.crosses, g.drawn = [], [], []
    g.where = board_at(120, 95, 100, 15)
    g.seen = lambda: paper(g.circles, g.crosses, g.where)
    send = arm.backend.send_positions

    def pinched(positions):  # a pen keeps the jaws 4% open
        if "gripper" in positions:
            positions = {**positions, "gripper": max(4.0, positions["gripper"])}
        return send(positions)

    arm.backend.send_positions = pinched
    yield g
    arm.disconnect()


def jump(arm):
    """Stands in for a motion: the arm is at its end at once."""
    def play(frames, watch=None) -> None:
        arm.backend.positions = {**arm.backend.positions, **frames[-1]}
    return play


def calibrate(g: TicTacToe, monkeypatch) -> None:
    corners, _ = corner_poses(Geometry(g.arm.to_degrees))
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
    game.seen_board = find_board(game.seen(), TO_SHEET)
    game.draw(ttt.cross(4))
    strokes = [p for p in sent if set(p) == set(JOINTS)]
    assert {p["gripper"] for p in strokes} == {game.arm.grip_goal}
    final = game.arm.positions()
    assert all(final[j] == pytest.approx(game.look[j], abs=0.01) for j in JOINTS if j != "gripper")


def test_waits_while_the_board_is_slid_into_view(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    good, blank, notes = game.seen, cv2.imencode(".jpg", np.full((480, 800), 190, np.uint8))[1].tobytes(), []
    game.seen = lambda: blank

    def note(text) -> None:
        notes.append(text)
        if "挪纸" in text:
            game.seen = good

    assert "该你" in game.start(False, note) or game.playing
    assert sum("挪纸" in n for n in notes) == 1 and any("看到棋盘了" in n for n in notes)


def test_gives_up_waiting_for_a_board(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(ttt, "PLACE_BOARD_S", 0.5)
    game.seen = lambda: cv2.imencode(".jpg", np.full((480, 800), 190, np.uint8))[1].tobytes()
    with pytest.raises(RobotError, match="没找到棋盘"):
        game.start(False, lambda _t: None)
    assert not game.playing


@pytest.mark.parametrize("cell", range(9))
def test_the_pen_only_rises_on_the_way_back(game, monkeypatch, cell) -> None:
    calibrate(game, monkeypatch)
    units = game.arm.to_units
    high = game.sheet.pose(95, 60, 60.0)
    # As on the real arm: the upper arm far back, the forearm down.
    game.look = {**high, "shoulder_lift": high["shoulder_lift"] - units("shoulder_lift", 95),
                 "elbow_flex": high["elbow_flex"] + units("elbow_flex", 60)}
    game.seen_board = find_board(game.seen(), TO_SHEET)
    frames = game._plan(game.sheet, game._board_on_sheet(game.sheet), ttt.cross(cell))
    height = lambda pose: game.sheet.geometry.tip(pose)[2] * 1000
    way = game._rise(frames[-1])
    assert min(map(height, way)) >= height(frames[-1]) - 0.5
    assert way[0] == pytest.approx(frames[-1]) and way[-1] == pytest.approx(game.look)
    steps = [abs(game.arm.to_degrees(j, b[j] - a[j])) * ttt.RATE_HZ for a, b in zip(way, way[1:]) for j in JOINTS]
    assert max(steps) < 60  # playback allows 80


def test_drawing_and_rising_are_one_motion(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    plays, play = [], game._play
    monkeypatch.setattr(game, "_play", lambda frames, watch=None: (plays.append((frames, watch)), play(frames, watch)))
    game.seen_board = find_board(game.seen(), TO_SHEET)
    game.draw(ttt.cross(4))
    drawing = next(frames for frames, watch in plays if watch is not None)
    assert drawing[-1] == pytest.approx(game.look)


def drawn_cell(game, cell: int) -> int:
    """Which cell of the paper (in the test's own numbering) a board cell is."""
    on_table = ttt._through(TO_SHEET, game.seen_board).tolist()
    spot = ttt._through(ttt._homography(ttt.UNIT, on_table), [ttt.centre(cell)])
    u, v = ttt._through(ttt._homography(game.where, ttt.UNIT), spot)[0]
    return int(v * 3) * 3 + int(u * 3)


def test_plays_a_whole_game(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    strokes = []

    def draw(lines, extra_mm=0.0, board=None):
        strokes.append(lines)
        if len(lines[0]) == 2:  # put the ink where the pen would really go
            cell = next(c for c in range(9) if ttt.cross(c) == lines)
            game.crosses.append(drawn_cell(game, cell))

    monkeypatch.setattr(game, "draw", draw)
    quiet = lambda _t: None
    assert "该你了" in game.start(True, quiet)
    assert "没看到新画的圈" in game.human_moved(quiet)  # nothing drawn yet
    said = ""
    while game.playing:  # the person always takes the last free cell
        game.circles.append(drawn_cell(game, [i for i in range(9) if not game.board[i]][-1]))
        game.where = board_at(120 + 4 * len(game.circles), 95, 100, 15 + 5 * len(game.circles))  # the paper slips
        said = game.human_moved(quiet)
    assert "我赢了" in said
    assert len(strokes[-1][0]) == 4  # the line through three
    assert "换一张空棋盘" in game.human_moved(quiet)  # the old board is still lying there


def test_a_used_board_is_refused(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    game.circles += [3, 7]
    assert "换一张空棋盘" in game.start(False, lambda _t: None)
    assert not game.playing


@pytest.mark.parametrize("begin", ["start", "moved"])
def test_a_circle_drawn_before_the_game_began_is_the_first_move(game, monkeypatch, begin) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    monkeypatch.setattr(game, "draw", lambda lines: game.crosses.append(
        drawn_cell(game, next(c for c in range(9) if ttt.cross(c) == lines))))
    game.circles.append(3)
    quiet = lambda _t: None
    said = game.human_moved(quiet) if begin == "moved" else game.start(False, quiet)
    assert "该你了" in said and game.playing
    assert sorted(game.board) == [""] * 7 + ["O", "X"]
    assert drawn_cell(game, game.board.index("O")) == 3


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
        runtime.arm.settings.joint_limits["shoulder_lift"] = (-100.0, 100.0)
        assert client.get("/tictactoe").status_code == 200
        with pytest.raises(RobotError, match="井字棋页面"):
            server._act(runtime, Intent("play_tictactoe", "", {"first": "user"}))
        refused = client.post("/api/tictactoe/corner", json={"corner": 0})
        assert refused.status_code == 409 and "放松手臂" in refused.json()["detail"]
        monkeypatch.setattr(runtime.arm, "grip_goal", 0.0)
        assert client.post("/api/tictactoe/relax", json={}).json()["guiding"]
        assert server._busy(runtime)
        corners, _ = corner_poses(Geometry(runtime.arm.to_degrees))
        for k, pose in enumerate([*corners, corners[0]]):
            monkeypatch.setattr(runtime.arm, "guided_positions", lambda pose=pose: dict(pose))
            action = "corner" if k < 4 else "look"
            assert client.post(f"/api/tictactoe/{action}", json={"corner": min(k, 3)}).status_code == 200
        client.post("/api/tictactoe/hold", json={})
        assert client.post("/api/tictactoe/image", json={"points": PIXELS}).json()["ready"]
        runtime.game.frame, runtime.game.settle_s = paper, 0.0
        monkeypatch.setattr(runtime.game, "_play", jump(runtime.arm))
        assert server._act(runtime, Intent("play_tictactoe", "", {"first": "user"}))[1] == "see_act"
        runtime.see_act._thread.join(timeout=20)
        state = client.get("/api/tictactoe").json()
        assert state["playing"] and "你先下" in state["run"]["lines"][-1]["text"]


def test_wrong_corners_can_be_replaced_one_by_one_or_cleared(game, monkeypatch) -> None:
    good, _ = corner_poses(Geometry(game.arm.to_degrees))
    game.arm.start_guiding()

    def mark(k, pose):
        monkeypatch.setattr(game.arm, "guided_positions", lambda: dict(pose))
        return game.teach(str(k))

    for k, wrong in enumerate((0, 2, 1, 3)):  # two corners swapped
        said = mark(k, good[wrong])
    assert "再标一遍" in said and "长方形" in game.missing()
    for k in range(4):
        said = mark(k, good[k])
    assert "都对上了" in said and game.sheet is not None
    game.forget()
    assert game.status()["corners"] == [False] * 4 and game.missing()
    game.arm.finish_guiding()


def test_saved_corners_are_read_after_the_arm_is_connected(monkeypatch, tmp_path: Path) -> None:
    from jarvis.robot import server
    from jarvis.robot.config import load_settings

    config = tmp_path / "server.toml"
    config.write_text('[robot]\nbackend = "mock"\nposes_file = "p.json"\nskills_file = "s.json"\n[camera]\nbackend = "demo"\n[llm]\nenabled = false\n', encoding="utf-8")
    connected = []
    connect = server.ArmController.connect
    monkeypatch.setattr(server.ArmController, "connect", lambda arm: (connect(arm), connected.append(1)))
    real = server.TicTacToe
    monkeypatch.setattr(server, "TicTacToe", lambda *args: (connected or pytest.fail("too early")) and real(*args))
    runtime = server.build_runtime(load_settings(config))
    assert runtime.game is not None
    runtime.arm.disconnect()


def moved_pen(game, monkeypatch, out_mm: float, left_mm: float, board=False):
    """A pen that sits elsewhere in the gripper than it did when calibrated,
    drawing on paper the camera can see."""
    ink_on_sheet = []
    to_image = np.linalg.inv(TO_SHEET)

    def seen():
        picture = cv2.imdecode(np.frombuffer(paper(board=game.where), np.uint8), 0) if board else None
        if picture is None:
            picture = np.full((480, 800), 190, np.uint8)
        for a, b in ink_on_sheet:
            ends = ttt._through(to_image, [a, b]) * np.float64([800, 480])
            cv2.line(picture, *[tuple(int(v) for v in e) for e in np.round(ends)], 120, 2, cv2.LINE_AA)
        return cv2.imencode(".jpg", picture)[1].tobytes()

    def play(frames, watch=None):
        sheet = game.sheet
        corners = np.array([t[:2] for t in sheet.tips])
        table = ttt._homography(corners * 1000, sheet.outline())
        desk = np.mean([t[2] for t in sheet.tips]) * 1000
        last = None
        for frame in frames:
            x, y, z, _ = sheet.geometry.tip(frame) * 1000
            out = np.array([x, y]) / np.hypot(x, y)
            x, y = np.array([x, y]) + out_mm * out + left_mm * np.array([-out[1], out[0]])
            here = ttt._through(table, [[x, y]])[0] if z - desk < game.trim_mm + 1.5 else None
            if last is not None and here is not None:
                ink_on_sheet.append((last, here))
            last = here
        jump(game.arm)(frames)

    game.seen = seen
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", play)
    return ink_on_sheet


@pytest.mark.parametrize("out_mm, left_mm", [(-23, 2), (12, -9), (0, 0)])
def test_a_pen_that_moved_is_corrected_from_where_the_test_cross_lands(game, monkeypatch, out_mm, left_mm) -> None:
    calibrate(game, monkeypatch)
    moved_pen(game, monkeypatch, out_mm, left_mm)
    quiet = lambda _t: None
    said = game.test_cross(quiet)
    assert ("自己改过来了" in said) == (bool(out_mm) or bool(left_mm)), said
    assert "落点准了" in game.test_cross(quiet)
    assert game.shift == pytest.approx([-out_mm, -left_mm], abs=ttt.MISS_MM)
    assert TicTacToe(game.arm, game.teacher, game.frame, game.path).shift == game.shift  # kept over a restart
    calibrate(game, monkeypatch)
    assert game.shift == [0.0, 0.0]


def test_a_pen_that_misses_the_paper_changes_nothing(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    game.seen = lambda: cv2.imencode(".jpg", np.full((480, 800), 190, np.uint8))[1].tobytes()
    assert "低一点" in game.test_cross(lambda _t: None)
    assert game.shift == [0.0, 0.0]


def test_a_cross_in_the_wrong_cell_ends_the_game_and_the_next_one_is_right(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    game.where = board_at(150, 110, 80, 0)
    drawn = moved_pen(game, monkeypatch, -23, 0, board=True)
    quiet = lambda _t: None
    assert "重新来" in game.start(True, quiet)
    assert not game.playing
    drawn.clear()  # a fresh board
    assert "该你了" in game.start(True, quiet)
    assert game.playing


def test_a_pen_pressed_into_the_paper_is_raised_but_never_lowered(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    send, read = game.arm.backend.send_positions, game.arm.backend.get_positions
    sheet = game.sheet
    paper_mm = 11.0  # the paper is this much higher than calibrated

    def real():  # the paper holds the pen tip up
        pose = read()
        tip = sheet.geometry.tip(pose)
        low = min(t[2] for t in sheet.tips) + paper_mm / 1000
        return sheet.geometry.solve(np.array([*tip[:2], low, tip[3]]), pose) if tip[2] < low else pose

    game.arm.backend.get_positions = real
    game.seen = lambda: cv2.imencode(".jpg", np.full((480, 800), 190, np.uint8))[1].tobytes()
    game.where = None
    assert game.trim_mm == 5.0
    assert "抬高" in game.test_cross(lambda _t: None)
    assert game.trim_mm == pytest.approx(5.0 + 6.0 - ttt.PRESS_MM, abs=0.7)
    raised = game.trim_mm
    assert "没看到" in game.test_cross(lambda _t: None)  # light enough now
    assert game.trim_mm == raised
    game.arm.backend.send_positions = send


def test_height_is_corrected_where_it_was_wrong(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    sheet = game.sheet
    out = lambda mm: min(([95.0, float(y)] for y in range(0, 190)), key=lambda s: abs(sheet._reach(s) * 1000 - sheet.middle - mm))
    far, near = out(30), out(-30)
    height = lambda spot: game.trim_mm + sheet.height_at(sheet._reach(spot) * 1000)
    low = height(near)
    assert game._change_height(6.0, far) == pytest.approx(6.0, abs=0.3)
    assert height(near) == pytest.approx(low, abs=0.3)
    assert game._change_height(-3.0, near) == pytest.approx(-3.0, abs=0.3)
    assert height(far) == pytest.approx(low + 6.0, abs=0.4)
    again = TicTacToe(game.arm, game.teacher, game.frame, game.path)
    assert again.tilt == game.tilt and again.sheet.tilt == tuple(game.tilt)
    tips = [sheet.geometry.tip(f)[2] * 1000 for f in sheet._strokes(
        [[60, 60], [130, 60], [130, 130], [60, 130]], [ttt.centre(4)], game.trim_mm, 0.0)]
    assert max(tips) - min(tips) == pytest.approx(ttt.LIFT_MM, abs=4.5)  # the tilt within one cross


@pytest.mark.parametrize("tries, words", [(1, False), (2, False), (9, True)])
def test_a_cross_that_hardly_shows_is_drawn_again_lower(game, monkeypatch, tries, words) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    heights, notes = [], []

    def draw(lines) -> None:
        cell = next(c for c in range(9) if ttt.cross(c) == lines)
        heights.append(game.trim_mm + min(game.tilt))
        if len(heights) >= tries:
            game.crosses.append(drawn_cell(game, cell))

    monkeypatch.setattr(game, "draw", draw)
    said = game.start(True, notes.append)
    assert "该你了" in said and game.playing and game.board.count("X") == 1
    assert len(heights) == min(tries, 2) and any("再描一遍" in n for n in notes) == (tries > 1)
    assert tries == 1 or heights[1] < heights[0]
    assert ("帮我描一下" in said) == words


def other_view(game, monkeypatch, moved=0.0):
    """The arm in a lower pose with its own picture of the same paper."""
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_play", jump(game.arm))
    old = dict(game.look)
    new = {**old, "elbow_flex": old["elbow_flex"] + 15}
    game.arm.backend.positions = dict(new)
    shares = ttt._homography([[0, 0], [1, 0], [1, 1], [0, 1]], [[0.06, -0.1], [0.97, -0.06], [0.92, 0.8], [0.1, 0.84]])
    scale = np.diag([800.0, 480.0, 1.0])
    warp = scale @ shares @ np.linalg.inv(scale)
    looks = []

    def seen() -> bytes:
        low = abs(game.arm.positions()["elbow_flex"] - new["elbow_flex"]) < 2
        if not looks or looks[-1] != low:
            looks.append(low)
        where = board_at(150 + (moved if len(looks) > 2 else 0), 105, 80, 5)
        jpeg = paper([], [], where)
        if not low:
            return jpeg
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0)
        return cv2.imencode(".jpg", cv2.warpPerspective(picture, warp, (800, 480), borderValue=130))[1].tobytes()

    game.seen = seen
    return old, new, looks


def test_a_new_viewing_pose_keeps_the_calibration(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    old, new, looks = other_view(game, monkeypatch)
    outline, corners = game.sheet.outline(), list(game.corners)
    from_old = ttt._through(ttt._homography(game.image, outline), ttt._through(np.linalg.inv(TO_SHEET), board_at(150, 105, 80, 5)))
    assert "记住了" in game.relook(lambda _t: None)
    assert looks == [True, False, True]
    assert game.look["elbow_flex"] == pytest.approx(new["elbow_flex"]) and game.corners == corners
    game._read()
    here = np.array(game._board_on_sheet(game.sheet))
    assert max(min(math.dist(a, b) for b in from_old) for a in here) < 3.0
    again = TicTacToe(game.arm, game.teacher, game.frame, game.path)
    assert again.look == game.look and again.next_look is None and again.missing() is None


def test_an_arm_that_sank_since_still_gets_the_pose_that_was_set(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    _, new, _ = other_view(game, monkeypatch)
    game.next_look = dict(new)
    game.arm.backend.positions = {**new, "elbow_flex": new["elbow_flex"] + 9}
    game.relook(lambda _t: None)
    assert game.look["elbow_flex"] == pytest.approx(new["elbow_flex"])


def test_paper_moved_between_the_looks_keeps_the_old_pose(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    old, new, _ = other_view(game, monkeypatch, moved=20.0)
    image = game.image
    with pytest.raises(RobotError, match="纸动了"):
        game.relook(lambda _t: None)
    assert game.look == old and game.image == image
    again = TicTacToe(game.arm, game.teacher, game.frame, game.path)
    assert again.next_look["elbow_flex"] == pytest.approx(new["elbow_flex"])  # no need to place the arm again


def test_the_pen_may_go_further_past_the_sheet_on_the_near_side() -> None:
    corners, _ = corner_poses(Geometry(to_degrees))
    sheet = Sheet(corners, to_degrees)
    middle = (sheet.width / 2, sheet.height / 2)
    past = {}
    for name, spot in (("top", (middle[0], -30.0)), ("bottom", (middle[0], sheet.height + 30.0))):
        past[name] = sheet._reach(spot) < sheet._reach(middle)
        if past[name]:
            sheet.pose(*spot, 0.0)
        else:
            with pytest.raises(RobotError, match="范围"):
                sheet.pose(*spot, 0.0)
    assert sorted(past.values()) == [False, True]


def test_a_test_cross_is_only_drawn_where_the_camera_sees(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    blank = np.full((480, 800), 190, np.uint8)
    assert game._free_spot(blank) is not None
    game.image = [[x * 3 + 2, y * 3] for x, y in game.image]  # all of the sheet beside the picture
    assert game._free_spot(blank) is None


def test_a_sagging_arm_is_brought_exactly_to_the_viewing_pose(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    sag = {"shoulder_lift": 3.0, "elbow_flex": -2.5}  # degrees short of wherever it is sent
    real = dict(game.look)

    def play(frames, watch=None) -> None:
        real.update({j: frames[-1][j] + game.arm.to_units(j, sag.get(j, 0.0)) for j in JOINTS})

    monkeypatch.setattr(game, "_play", play)
    monkeypatch.setattr(game.arm, "positions", lambda: dict(real))
    game._to_look()
    off = [abs(game.arm.to_degrees(j, real[j] - game.look[j])) for j in JOINTS if j != "gripper"]
    assert max(off) <= ttt.LOOK_DEG


def test_an_arm_that_cannot_get_back_up_says_so(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    drooping = {**game.look, "elbow_flex": game.look["elbow_flex"] + 15}
    plays = []
    monkeypatch.setattr(game, "_play", lambda frames, watch=None: plays.append(frames))
    monkeypatch.setattr(game.arm, "positions", lambda: dict(drooping))
    with pytest.raises(RobotError, match="抬回"):
        game._to_look()
    assert 2 <= len(plays) <= 5 and plays[1][0] == pytest.approx(drooping)  # a few fresh starts, no more


def test_far_cells_are_reached_by_lifting_with_a_flatter_pen(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    sheet = game.sheet
    solve, tried = sheet.geometry.solve, []

    def short(target, seed):  # lifted, this arm only gets there with the pen leaning out
        if target[2] > min(t[2] for t in sheet.tips) + 0.02:
            tried.append(target[3])
            if target[3] > max(t[3] for t in sheet.tips) - math.radians(4):
                raise RobotError("这个位置笔够不到，请把棋盘挪近一点。")
        return solve(target, seed)

    board = [[70, 45], [140, 45], [140, 115], [70, 115]]
    plain = sheet.strokes(board, [ttt.centre(4)], 0.0)
    monkeypatch.setattr(sheet.geometry, "solve", short)
    leaning = sheet.strokes(board, [ttt.centre(4)], 0.0)
    assert tried
    at_paper = lambda frames: [sheet.geometry.tip(f) for f in frames if sheet.geometry.tip(f)[2] < min(map(lambda f: sheet.geometry.tip(f)[2], frames)) + 0.0005]
    assert np.allclose(at_paper(plain)[0], at_paper(leaning)[0], atol=0.002)  # the same on the paper


def test_settings_are_saved_though_windows_holds_the_file_for_a_moment(game, monkeypatch) -> None:
    replace, refused = Path.replace, []

    def busy(self, target):
        if len(refused) < 2:
            refused.append(1)
            raise PermissionError("in use")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    game.adjust(-1)
    assert len(refused) == 2 and game.path.exists()


def test_me_first_does_not_invent_a_circle(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    monkeypatch.setattr(ttt, "HANDS_OFF_S", 0.0)
    monkeypatch.setattr(game, "_look_for_board", lambda note, first=True: [0.03] + [0.0] * 8)  # a smudge
    monkeypatch.setattr(game, "_my_turn", lambda note: "drew")
    assert game.start(True, lambda _t: None) == "drew" and game.board == [""] * 9
    monkeypatch.setattr(game, "_look_for_board", lambda note, first=True: [0.2] + [0.0] * 8)
    assert "第 1 行第 1 列" in game.start(True, lambda _t: None) and not game.playing


def test_says_which_way_to_slide_a_hidden_or_distant_board(game, monkeypatch) -> None:
    calibrate(game, monkeypatch)
    game.seen_board = find_board(game.seen(), TO_SHEET)
    x, y = np.mean(game.seen_board, axis=0)
    monkeypatch.setattr(ttt, "GRIPPER", [[x - 0.02, y - 0.02], [x + 0.02, y - 0.02], [x, y + 0.02]])
    with pytest.raises(RobotError, match="远离机械臂"):
        game._check_place()
    monkeypatch.setattr(ttt, "GRIPPER", [[2.0, 2.0], [2.1, 2.0], [2.0, 2.1]])
    game._check_place()
    plan, calls = game._plan, []

    def far(*args):
        calls.append(args)
        if len(calls) < 4:
            raise RobotError("这个位置笔够不到，请把棋盘挪近一点。")
        return plan(*args)

    monkeypatch.setattr(game, "_plan", far)
    with pytest.raises(RobotError, match="往机械臂这边挪大约 2 厘米"):
        game._check_place()


@pytest.mark.parametrize("drift", [(0, 0), (14, -9), (-22, 6)])
def test_old_marks_are_not_new_when_the_view_moved_a_little(drift) -> None:
    board = board_at(150, 110, 80, 10)
    place = ttt._homography(ttt.UNIT, board)
    wanted = ttt._through(place, [ttt.centre(4)])[0]
    before = ttt._grey(paper([1], [6, 2], board=board))
    for crosses, found in (([6, 2, 4], True), ([6, 2], False)):
        after = ttt._grey(paper([1], crosses, board=board))
        after = cv2.warpAffine(after, np.float32([[1, 0, drift[0]], [0, 1, drift[1]]]), (800, 480), borderMode=cv2.BORDER_REPLICATE)
        seen = ttt.find_new_mark(before, after, TO_SHEET, wanted)
        assert (seen is not None) == found
        if found:
            assert np.hypot(*(np.array(seen) - wanted)) < 2.0


def test_two_strokes_that_do_not_meet_are_one_mark() -> None:
    # 2026-12-20: 14 x 24 mm around (98, 67) and 9 x 30 mm around (114, 63) were taken for two marks.
    before = np.full((480, 800), 190, np.uint8)
    after = before.copy()
    for a, b in (((92, 56), (104, 78)), ((118, 49), (110, 77))):
        ends = ttt._through(np.linalg.inv(TO_SHEET), [a, b]) * np.float64([800, 480])
        cv2.line(after, *[tuple(int(v) for v in e) for e in ends], 120, 2, cv2.LINE_AA)
    seen = ttt.find_new_mark(before, after, TO_SHEET, (94, 62))
    assert seen == pytest.approx([105, 63.5], abs=1.0)
