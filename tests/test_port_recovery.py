from types import SimpleNamespace

import pytest

from jarvis.robot.robot import with_port_recovery


class FakePort:
    def __init__(self) -> None:
        self.is_using = True
        self.cleared = 0

    def clearPort(self) -> None:
        self.cleared += 1


def make_robot() -> SimpleNamespace:
    return SimpleNamespace(bus=SimpleNamespace(port_handler=FakePort()))


def test_stuck_busy_flag_is_cleared_and_retried_once() -> None:
    robot = make_robot()
    calls = []

    def action():
        calls.append(robot.bus.port_handler.is_using)
        if robot.bus.port_handler.is_using:
            raise ConnectionError("Failed to read. [TxRxResult] Port is in use!")
        return "ok"

    assert with_port_recovery(robot, action) == "ok"
    assert calls == [True, False]
    assert robot.bus.port_handler.cleared == 1


def test_other_connection_errors_are_not_retried() -> None:
    robot = make_robot()
    calls = []

    def action():
        calls.append(1)
        raise ConnectionError("[TxRxResult] There is no status packet!")

    with pytest.raises(ConnectionError):
        with_port_recovery(robot, action)
    assert calls == [1]


def test_persistent_busy_error_is_raised_after_one_retry() -> None:
    robot = make_robot()
    calls = []

    def action():
        calls.append(1)
        raise ConnectionError("Port is in use!")

    with pytest.raises(ConnectionError):
        with_port_recovery(robot, action)
    assert calls == [1, 1]
