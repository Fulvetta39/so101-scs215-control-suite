from __future__ import annotations

import math
import random

import pytest

from jarvis.perception.watch import arm_agreement, choose_kind
from jarvis.robot.imitation import EVEN_DEG_PER_S, ArmSample, HandSample, even_pace, retarget, retarget_arm, steady
from jarvis.robot.robot import JOINTS

BASE = {joint: 0.0 for joint in JOINTS}
FPS = 12  # what the wrist camera and both models manage


def same(_joint, value):
    return value


def wave(t, size=1.0):  # three waves in five seconds
    return size * math.sin(2 * math.pi * 0.6 * t)


def turns(values, least):
    """Changes of direction, ignoring wobbles smaller than `least`."""
    count, way, mark = 0, 0, values[0]
    for v in values:
        if way >= 0 and v < mark - least:
            count, way, mark = count + (way > 0), -1, v
        elif way <= 0 and v > mark + least:
            count, way, mark = count + (way < 0), 1, v
        elif way * (v - mark) > 0 or way == 0 and abs(v - mark) > least:
            mark = v
    return count


def test_three_waves_stay_three_waves_when_the_angles_tremble() -> None:
    noise = random.Random(1)
    samples = [ArmSample(i / FPS, 0.0, wave(i / FPS, 35) + noise.gauss(0, 10), 0.0) for i in range(5 * FPS)]
    elbow = [f["elbow_flex"] for f in retarget_arm(samples, BASE, same, same)]
    assert turns(elbow, 12.0) == 6  # three tops and three bottoms, no extra jerks
    raw = [s.delbow for s in samples]
    assert turns(raw, 12.0) > 6  # without smoothing there are jerks in between
    assert max(elbow) - min(elbow) > 45


def test_steady_has_no_delay_and_keeps_a_slow_wave() -> None:
    values = [wave(i / 30) for i in range(150)]
    calm = steady(values, 30.0, 0.1)
    assert max(calm) > 0.9
    assert calm.index(max(calm)) == pytest.approx(values.index(max(values)), abs=1)


def test_a_fast_wave_is_slowed_evenly_and_keeps_its_size() -> None:
    samples = [HandSample(i / 30, 0.25 * math.sin(2 * math.pi * 1.5 * i / 30), 0.0, 0.0) for i in range(90)]
    pans = [f["shoulder_pan"] for f in retarget(samples, BASE, same, same)[:-1]]
    speeds = [abs(b - a) * 30 for a, b in zip(pans, pans[1:])]
    assert max(speeds) <= EVEN_DEG_PER_S * 1.01  # playback allows 80, so it never brakes
    assert max(pans) > 15 and min(pans) < -15
    assert len(pans) > 130
    slow = [{**BASE, "shoulder_pan": float(k)} for k in range(10)]
    assert even_pace(slow, same, 30.0) == slow


def watched(arm):
    times = [i / FPS for i in range(5 * FPS)]
    noise = random.Random(2)
    hand = [(t, (0.5 + wave(t, 0.15) + noise.gauss(0, 0.004), 0.5 - 0.1 * abs(wave(t)), 0.0)) for t in times]
    return [(t, arm(t, noise)) for t in times], hand


def test_an_arm_that_does_not_fit_the_hand_was_guessed() -> None:
    real, hand = watched(lambda t, n: (10.0 + wave(t, 5) + n.gauss(0, 2), 90 + wave(t, 35) + n.gauss(0, 5), 0.0))
    assert arm_agreement(real, hand) > 0.8
    assert choose_kind(60, 60, 175.0, 60, arm_agreement(real, hand)) == "arm"
    guessed, hand = watched(lambda t, n: (10.0 + n.gauss(0, 4), 90 + n.gauss(0, 25), 0.0))
    assert arm_agreement(guessed, hand) < 0.4
    assert choose_kind(60, 60, 175.0, 60, arm_agreement(guessed, hand)) == "hand"


def test_without_a_moving_hand_the_arm_is_believed() -> None:
    arm, hand = watched(lambda t, n: (0.0, wave(t, 35), 0.0))
    still = [(t, (0.5, 0.5, 0.0)) for t, _ in hand]
    assert arm_agreement(arm, still) is None and arm_agreement(arm, []) is None
    assert choose_kind(60, 60, 60.0, 0, None) == "arm"
