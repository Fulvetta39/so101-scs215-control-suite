from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from jarvis.robot.gaze import TIP_MIN_M, Gaze
from jarvis.robot.point_look import NO_FINGER, draw_line
from jarvis.robot.see_act import CLEAR_VIEW_Y, FLEX_DEG_PER_HEIGHT, PAN_DEG_PER_WIDTH, SeeActLoop
from jarvis.robot.tictactoe import Geometry

TASK = "我指的方向桌上有什么"


class Desk:
    """An object at (pan, flex) degrees from the first view; the gripper hides the lower middle."""

    def __init__(self, thing, *, limit=90.0, loses_it_after=99):
        self.thing, self.limit, self.loses_it_after = thing, limit, loses_it_after
        self.at = [0.0, 0.0]
        self.views, self.sightings = [], 0
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))

    def move(self, offsets):
        self.at[0] += offsets.get("shoulder_pan", 0.0)
        self.at[1] = min(self.limit, self.at[1] + offsets.get("wrist_flex", 0.0))

    def create(self, **kwargs):
        self.views.append(tuple(self.at))
        report = {"seen": False, "covered": False, "answer": "没有东西。"}
        if self.thing:
            x = 0.5 + (self.thing[0] - self.at[0]) / PAN_DEG_PER_WIDTH
            y = 0.5 + (self.thing[1] - self.at[1]) / FLEX_DEG_PER_HEIGHT
            if 0 <= x <= 1 and 0 <= y <= 1:
                behind = bool(y > 0.7 and 0.3 < x < 0.7)
                report["covered"] = behind
                if not behind and self.sightings < self.loses_it_after:
                    self.sightings += 1
                    report = {"seen": True, "covered": bool(y > 0.6), "x": float(x * 1000), "y": float(y * 1000), "answer": "你指的是一个杯子。"}
        call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(report)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])

    def loop(self, finger, angles=True, stopped=lambda: False):
        return SeeActLoop(self.client, "vl", frame=lambda: b"", pose=lambda: "", move=self.move, stopped=stopped,
                          pointing=lambda: finger, angles=(lambda: tuple(self.at)) if angles else None, settle_s=0)


DOWN = {"found": True, "dx": 0.127, "dy": 0.992, "x": 0.212, "y": 0.665}  # measured 2026-12-20


def on_line(finger, degrees, aside=0.0):
    right, down = finger["dx"] * PAN_DEG_PER_WIDTH, finger["dy"] * FLEX_DEG_PER_HEIGHT
    n = np.hypot(right, down)
    return ((finger["x"] - 0.5) * PAN_DEG_PER_WIDTH + (degrees * right - aside * down) / n,
            (finger["y"] - 0.5) * FLEX_DEG_PER_HEIGHT + (degrees * down + aside * right) / n)


@pytest.mark.parametrize("angles", [True, False])
@pytest.mark.parametrize("degrees", [4, 12, 24, 40, 60])
@pytest.mark.parametrize("finger", [DOWN, {"found": True, "dx": 0.8, "dy": 0.6, "x": 0.4, "y": 0.4}])
def test_finds_what_the_finger_points_at_near_or_far_and_puts_it_clear_of_the_gripper(finger, degrees, angles) -> None:
    desk = Desk(on_line(finger, degrees, aside=3))
    assert desk.loop(finger, angles).run(TASK) == "你指的是一个杯子。"
    x = 0.5 + (desk.thing[0] - desk.at[0]) / PAN_DEG_PER_WIDTH
    y = 0.5 + (desk.thing[1] - desk.at[1]) / FLEX_DEG_PER_HEIGHT
    assert abs(x - 0.5) < 0.1 and abs(y - CLEAR_VIEW_Y) < 0.1


def test_nothing_there_is_said_after_a_few_looks_along_the_line_only() -> None:
    desk = Desk(None)
    assert "没看到什么" in desk.loop(DOWN).run(TASK)
    assert 2 <= len(desk.views) <= 5
    assert max(abs(pan) for pan, _ in desk.views) < 20  # never off to the side
    desk = Desk(None, limit=20.0)  # the wrist reaches its limit: no looking at the same place again and again
    desk.loop(DOWN).run(TASK)
    assert len(desk.views) <= 3


def test_losing_sight_once_does_not_send_it_elsewhere() -> None:
    desk = Desk(on_line(DOWN, 30, aside=4), loses_it_after=1)
    assert desk.loop(DOWN).run(TASK) == "你指的是一个杯子。"
    assert len(desk.views) <= 3


def test_no_finger_means_no_motion_and_stop_means_stop() -> None:
    desk = Desk(on_line(DOWN, 20))
    assert desk.loop({"found": False}).run(TASK) == NO_FINGER
    assert desk.views == [] and desk.at == [0.0, 0.0]
    assert desk.loop(DOWN, stopped=lambda: True).run(TASK) == "已经停下了。"
    assert desk.at == [0.0, 0.0]


def test_the_line_is_drawn_where_the_finger_points() -> None:
    jpeg = cv2.imencode(".jpg", np.full((480, 800, 3), 200, np.uint8))[1].tobytes()
    image = cv2.imdecode(np.frombuffer(draw_line(jpeg, (0.25, -0.2), (0.25, 1.3)), np.uint8), 1).astype(int)
    red = np.argwhere(image[..., 2] - image[..., 0] > 80)
    assert len(red) > 200 and np.abs(red[:, 1] - 200).max() < 15
    assert draw_line(b"", (0, 0), (1, 1)) == b""


def test_something_beside_the_line_that_vanishes_is_not_the_answer() -> None:
    # 2026-12-20: a thing on the bed, 9 degrees off and gone at the second look, was reported.
    desk = Desk(on_line(DOWN, 12, aside=9), loses_it_after=1)
    assert "没看到什么" in desk.loop(DOWN).run(TASK)
    desk = Desk(on_line(DOWN, 30, aside=20))
    assert "没看到什么" in desk.loop(DOWN).run(TASK)


UNITS = {"shoulder_pan": 0.95, "shoulder_lift": 1.2, "elbow_flex": 1.32, "wrist_flex": 1.09, "wrist_roll": 1.15, "gripper": 1.75}
FACE_HOME = {"shoulder_pan": 0.0, "shoulder_lift": -99.0, "elbow_flex": 9.1, "wrist_flex": 62.0, "wrist_roll": -81.0, "gripper": 6.0}


class Arm:
    def __init__(self):
        self.pose = dict(FACE_HOME)
        self.settings = SimpleNamespace(joint_limits={j: (-100.0, 100.0) for j in UNITS})

    def positions(self):
        return dict(self.pose)

    def to_degrees(self, joint, units):
        return units / UNITS[joint]

    def to_units(self, joint, degrees):
        return degrees * UNITS[joint]

    def go(self, offsets):
        for joint, deg in offsets.items():
            self.pose[joint] = max(-100.0, min(100.0, self.pose[joint] + deg * UNITS[joint]))


def test_the_elbow_helps_to_look_down_at_the_desk_and_comes_back() -> None:
    arm = Arm()
    gaze, shape = Gaze(arm), Geometry(arm.to_degrees)
    start = gaze.pitch(arm.pose)
    assert gaze.split({"shoulder_pan": 10, "wrist_flex": 20}) == {"shoulder_pan": 10, "wrist_flex": 20}  # the wrist can
    for _ in range(4):
        arm.go(gaze.split({"wrist_flex": 15.0}))
    assert gaze.pitch(arm.pose) - start == pytest.approx(60, abs=0.5)  # the wrist alone stops at 35
    for _ in range(6):
        arm.go(gaze.split({"wrist_flex": 15.0}))
        assert shape.tip(arm.pose)[2] >= TIP_MIN_M
    arm.go(gaze.split({"wrist_flex": start - gaze.pitch(arm.pose)}))
    assert arm.pose == pytest.approx(FACE_HOME, abs=0.01)


def test_an_elbow_someone_else_moved_is_left_alone() -> None:
    arm = Arm()
    gaze = Gaze(arm)
    arm.go(gaze.split({"wrist_flex": 50.0}))
    arm.pose["elbow_flex"] = 80.0
    assert gaze.split({"wrist_flex": -20.0}) == {"wrist_flex": -20.0}
