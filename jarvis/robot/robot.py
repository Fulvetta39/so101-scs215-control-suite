from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Protocol

from .config import RobotSettings

LOGGER = logging.getLogger(__name__)

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class RobotError(RuntimeError):
    """Raised when an arm command cannot be completed safely."""


def with_port_recovery(robot, action):
    """Run a bus action, clearing a stuck SDK "port busy" flag once.

    The Feetech SDK sets ``port_handler.is_using`` for each transaction and can
    leave it set if a transaction is interrupted, after which every call fails
    with "Port is in use" (seen on the real arm 2026-12-07). All bus access in
    this module is serialized by one lock, so the flag cannot belong to a live
    transaction when this runs.
    """
    try:
        return action()
    except ConnectionError as exc:
        if "Port is in use" not in str(exc):
            raise
        LOGGER.warning("Clearing stuck serial busy flag and retrying once: %s", exc)
        port = robot.bus.port_handler
        port.clearPort()
        port.is_using = False
        return action()


class ArmBackend(Protocol):
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def get_positions(self) -> dict[str, float]: ...
    def send_positions(self, positions: dict[str, float]) -> dict[str, float]: ...
    def stream_positions(self, positions: dict[str, float]) -> None: ...
    def hold(self) -> None: ...
    def freeze(self) -> None: ...
    def resume(self) -> None: ...
    def units_per_degree(self) -> dict[str, float] | None: ...


class PoseStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()

    def load(self) -> dict[str, dict[str, float]]:
        with self._lock:
            if not self.path.exists():
                return {}
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RobotError(f"姿态文件无法读取：{exc}") from exc
        result: dict[str, dict[str, float]] = {}
        for name, pose in payload.items():
            if not isinstance(pose, dict) or not all(joint in pose for joint in JOINTS):
                raise RobotError(f"姿态 {name!r} 不包含全部 SO101 关节。")
            result[str(name)] = {joint: float(pose[joint]) for joint in JOINTS}
        return result

    def names(self) -> list[str]:
        return sorted(self.load())

    def save(self, name: str, positions: dict[str, float]) -> dict[str, float]:
        clean_name = name.strip()
        if not clean_name or len(clean_name) > 64:
            raise RobotError("姿态名称必须为 1 到 64 个字符。")
        pose = {joint: float(positions[joint]) for joint in JOINTS}
        with self._lock:
            current = self.load()
            current[clean_name] = pose
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(current, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.path)
        return pose


class MockArm:
    def __init__(self, initial: dict[str, float]):
        self.initial = dict(initial)
        self.positions = dict(initial)
        self._lock = threading.Lock()

    def connect(self) -> None:
        LOGGER.info("Mock SO101 connected")

    def disconnect(self) -> None:
        LOGGER.info("Mock SO101 disconnected")

    def get_positions(self) -> dict[str, float]:
        with self._lock:
            return dict(self.positions)

    def send_positions(self, positions: dict[str, float]) -> dict[str, float]:
        with self._lock:
            for joint, value in positions.items():
                if joint not in JOINTS:
                    raise RobotError(f"未知关节 {joint!r}")
                self.positions[joint] = float(value)
            return dict(self.positions)

    def stream_positions(self, positions: dict[str, float]) -> None:
        self.send_positions(positions)

    def hold(self) -> None:
        return None

    def freeze(self) -> None:
        return None

    def resume(self) -> None:
        return None

    def relax(self, joints) -> None:
        return None

    def tighten(self, joints) -> None:
        return None

    def units_per_degree(self) -> dict[str, float] | None:
        return None


# SCS215: 10-bit position register spanning 300 degrees.
SCS215_DEGREES_PER_STEP = 300.0 / 1024.0


class LeRobotArm:
    def __init__(self, settings: RobotSettings):
        self.settings = settings
        self._robot = None
        self._lock = threading.RLock()

    def connect(self) -> None:
        if self._robot is not None:
            return
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as exc:
            raise RobotError(
                "未安装 LeRobot 真机依赖。请运行："
                'pip install -e ".[robot]"'
            ) from exc

        config = SO101FollowerConfig(
            port=self.settings.port,
            id=self.settings.id,
            max_relative_target=self.settings.max_relative_target_degrees,
            disable_torque_on_disconnect=True,
        )
        robot = SO101Follower(config)
        try:
            # Connect the bus without enabling torque. The existing course
            # calibration is loaded from disk and verified before any target is sent.
            robot.bus.connect()
            if not robot.is_calibrated:
                raise RobotError(
                    "SO215 尚未加载校准文件。请先使用课程控制套件完成校准。"
                )
            self._hold_and_enable(robot)
        except Exception:
            try:
                robot.disconnect()
            except Exception:
                pass
            raise
        self._robot = robot
        LOGGER.info("SO101 connected on %s", self.settings.port)

    def disconnect(self) -> None:
        with self._lock:
            if self._robot is not None:
                self._robot.disconnect()
                self._robot = None

    def _require_robot(self):
        if self._robot is None:
            raise RobotError("SO101 尚未连接。")
        return self._robot

    def get_positions(self) -> dict[str, float]:
        with self._lock:
            robot = self._require_robot()
            observation = with_port_recovery(robot, robot.get_observation)
        return {
            joint: float(observation[f"{joint}.pos"])
            for joint in JOINTS
            if f"{joint}.pos" in observation
        }

    def send_positions(self, positions: dict[str, float]) -> dict[str, float]:
        action = {}
        for joint, value in positions.items():
            if joint not in JOINTS:
                raise RobotError(f"未知关节 {joint!r}")
            action[f"{joint}.pos"] = float(value)
        with self._lock:
            robot = self._require_robot()
            sent = with_port_recovery(robot, lambda: robot.send_action(action))
        return {
            key.removesuffix(".pos"): float(value)
            for key, value in sent.items()
            if key.endswith(".pos")
        }

    def stream_positions(self, positions: dict[str, float]) -> None:
        clean = {
            joint: float(value)
            for joint, value in positions.items()
            if joint in JOINTS
        }
        if len(clean) != len(positions):
            raise RobotError("平滑伺服包含未知关节。")
        with self._lock:
            robot = self._require_robot()
            with_port_recovery(robot, lambda: robot.bus.sync_write("Goal_Position", clean))

    def hold(self) -> None:
        with self._lock:
            robot = self._require_robot()
            failed = []
            for joint in JOINTS:  # one bad servo must not leave the others powered
                try:
                    with_port_recovery(robot, lambda: robot.bus.disable_torque([joint], num_retry=2))
                except RuntimeError as exc:
                    # The servo answered, and did it, but flagged a fault (low voltage).
                    LOGGER.warning("Torque off on %s with a fault flag: %s", joint, exc)
                except Exception as exc:
                    failed.append(f"{joint}: {exc}")
            if failed:
                raise RobotError("卸力没有全部成功：" + "；".join(failed))

    def freeze(self) -> None:
        """Stop in place with torque kept on: goal := present position."""
        with self._lock:
            robot = self._require_robot()
            present = {
                joint: robot.bus.read("Present_Position", joint, normalize=False)
                for joint in JOINTS
            }
            robot.bus.sync_write("Goal_Position", present, normalize=False)

    def resume(self) -> None:
        with self._lock:
            robot = self._require_robot()
            with_port_recovery(robot, lambda: self._hold_and_enable(robot))

    def units_per_degree(self) -> dict[str, float] | None:
        """Per-joint LeRobot normalized units per real degree.

        LeRobot maps each joint's calibrated [range_min, range_max] onto
        [-100, 100] (gripper: [0, 100]), so one unit is a different angle on
        every joint.
        """
        robot = self._require_robot()
        result: dict[str, float] = {}
        for joint in JOINTS:
            calibration = robot.calibration[joint]
            span_steps = float(calibration.range_max - calibration.range_min)
            if span_steps <= 0:
                raise RobotError(f"关节 {joint} 的校准范围无效。")
            span_units = 100.0 if joint == "gripper" else 200.0
            result[joint] = span_units / (span_steps * SCS215_DEGREES_PER_STEP)
        return result

    def relax(self, joints) -> None:
        """Torque off for some joints only; the others keep holding."""
        with self._lock:
            robot = self._require_robot()
            with_port_recovery(robot, lambda: robot.bus.disable_torque(list(joints)))

    def tighten(self, joints) -> None:
        """Hold the given joints where they are; the others are not touched."""
        with self._lock:
            robot = self._require_robot()
            with_port_recovery(robot, lambda: self._hold_and_enable(robot, tuple(joints)))

    def _hold_and_enable(self, robot, joints=JOINTS) -> None:
        robot.bus.disable_torque(list(joints))
        hold = {
            joint: robot.bus.read("Present_Position", joint, normalize=False)
            for joint in joints
        }
        robot.bus.sync_write("Goal_Position", hold, normalize=False)
        time.sleep(0.2)
        goal = {
            joint: robot.bus.read(
                "Goal_Position",
                joint,
                normalize=False,
                num_retry=2,
            )
            for joint in joints
        }
        # SCS215 can round one register step while latching the hold target.
        mismatched = {}
        tolerated = {}
        for joint in joints:
            delta = abs(goal[joint] - hold[joint])
            calibration = robot.calibration[joint]
            at_boundary = goal[joint] in (
                calibration.range_min,
                calibration.range_max,
            )
            # With torque disabled, a joint can rest a few SCS register
            # units outside its calibrated range. If the hold target is
            # clamped to that range boundary, allow up to three units so
            # enabling torque makes only a sub-degree correction.
            tolerance = 3 if at_boundary else 1
            if delta > tolerance:
                mismatched[joint] = (hold[joint], goal[joint])
            elif delta > 1:
                tolerated[joint] = (hold[joint], goal[joint])
        if mismatched:
            detail = ", ".join(
                f"{joint}: present={present}, goal={target}"
                for joint, (present, target) in mismatched.items()
            )
            raise RobotError(
                f"当前位置保持目标回读不一致，拒绝开启力矩。{detail}"
            )
        if tolerated:
            detail = ", ".join(
                f"{joint}: present={present}, goal={target}"
                for joint, (present, target) in tolerated.items()
            )
            LOGGER.warning("Accepting clamped hold-target tolerance: %s", detail)
        if len(joints) < len(JOINTS):  # configure() would let go of the rest
            robot.bus.enable_torque(list(joints))
            return
        robot.configure()


def make_backend(settings: RobotSettings) -> ArmBackend:
    if settings.backend == "lerobot":
        return LeRobotArm(settings)
    if settings.backend != "mock":
        raise RobotError(f"未知机械臂后端：{settings.backend!r}")

    poses = PoseStore(settings.poses_file).load()
    initial = poses.get("home")
    if initial is None:
        initial = {
            "shoulder_pan": 0.0,
            "shoulder_lift": -8.0,
            "elbow_flex": 22.0,
            "wrist_flex": -5.0,
            "wrist_roll": 0.0,
            "gripper": 70.0,
        }
    return MockArm(initial)


class ArmController:
    """Joint-space controller with interpolation and conservative motion limits."""

    SMOOTH_RATE_HZ = 30.0
    SMOOTH_MAX_VELOCITY = 20.0
    SMOOTH_ACCELERATION = 60.0
    SMOOTH_TARGET_LEAD = 4.0
    SMOOTH_DEADBAND = 0.03
    # Follow-error watchdog: the 30 Hz loop is open-loop, so compare the
    # streamed command with the measured position a few times per second.
    SMOOTH_FOLLOW_CHECK_EVERY = 5
    SMOOTH_FOLLOW_ERROR_DEG = 10.0
    SMOOTH_FOLLOW_ERROR_S = 1.0

    def __init__(self, settings: RobotSettings):
        self.settings = settings
        self.backend = make_backend(settings)
        self.poses = PoseStore(settings.poses_file)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        # True only when the latched stop also removed torque (emergency stop).
        self._torque_off = False
        # True while a hand-guided demonstration is being recorded (torque off).
        self._teaching = False
        self._units_per_degree: dict[str, float] | None = None
        self._connected = False
        self._last_error: str | None = None
        self._smooth_lock = threading.Lock()
        self._smooth_stop = threading.Event()
        self._smooth_thread: threading.Thread | None = None
        self._smooth_target: dict[str, float] = {}
        self._smooth_command: dict[str, float] = {}
        self._smooth_velocity: dict[str, float] = {}
        # Gripper goal while holding something; motions keep sending it, since
        # sending the measured opening back would let go of the object.
        self.grip_goal: float | None = None
        self._guiding = False

    def connect(self) -> None:
        with self._lock:
            self.backend.connect()
            if self.settings.degree_conversion == "calibration":
                self._units_per_degree = self.backend.units_per_degree()
            elif self.settings.degree_conversion != "fixed":
                raise RobotError(
                    f"未知 degree_conversion：{self.settings.degree_conversion!r}"
                )
            self._connected = True
            self._stop.clear()
            self._torque_off = False

    def disconnect(self) -> None:
        self.stop_smooth_tracking()
        with self._lock:
            try:
                self.backend.hold()
            except Exception:
                LOGGER.exception("Could not hold pose during disconnect")
            self.backend.disconnect()
            self._connected = False

    def _ensure_ready(self) -> None:
        if not self._connected:
            raise RobotError("机械臂尚未连接。")
        if self._stop.is_set():
            raise RobotError("急停/停止已触发。请确认现场安全后点击恢复再操作。")
        if self._teaching:
            raise RobotError("正在示教（已卸力），请先结束示教。")

    def units_per_degree(self, joint: str) -> float:
        """Controller units for one real degree of ``joint``."""
        if self._units_per_degree is not None:
            return self._units_per_degree[joint]
        return self.settings.control_units_per_degree

    def to_units(self, joint: str, degrees: float) -> float:
        return degrees * self.units_per_degree(joint)

    def to_degrees(self, joint: str, units: float) -> float:
        return units / self.units_per_degree(joint)

    def _interrupt_hardware(self) -> None:
        """Act on a latched stop from inside a motion loop."""
        if self._torque_off:
            self.backend.hold()
        else:
            self.backend.freeze()

    def clamp_position(self, joint: str, value: float) -> float:
        limits = self.settings.joint_limits.get(joint)
        if limits is None:
            raise RobotError(f"关节 {joint!r} 没有配置安全范围。")
        return max(limits[0], min(limits[1], float(value)))

    def positions(self) -> dict[str, float]:
        with self._lock:
            self._ensure_ready()
            return self.backend.get_positions()

    def update_smooth_target(self, deltas_degrees: dict[str, float]) -> dict[str, object]:
        """Accumulate a visual-servo target consumed by a 30 Hz software loop."""
        allowed = {"shoulder_pan", "shoulder_lift", "wrist_flex"}
        if not deltas_degrees or not set(deltas_degrees).issubset(allowed):
            raise RobotError("平滑伺服只能控制规定的三个关节。")
        with self._lock:
            self._ensure_ready()
            current = self.backend.get_positions()

        with self._smooth_lock:
            thread_alive = self._smooth_thread is not None and self._smooth_thread.is_alive()
            if not thread_alive or self._smooth_stop.is_set():
                self._smooth_target = dict(current)
                self._smooth_command = dict(current)
                self._smooth_velocity = {joint: 0.0 for joint in allowed}
                self._smooth_stop.clear()
                self._smooth_thread = threading.Thread(
                    target=self._smooth_loop,
                    name="so101-smooth-servo",
                    daemon=True,
                )
                self._smooth_thread.start()

            for joint, value in deltas_degrees.items():
                requested = float(value)
                if not math.isfinite(requested):
                    raise RobotError("平滑伺服增量必须是有限数值。")
                requested = max(-6.0, min(6.0, requested))
                units = self.to_units(joint, requested)
                # Each visual update replaces the short look-ahead target
                # relative to the current command. Accumulating every frame
                # causes the arm to keep chasing stale errors after the face
                # has already returned to the center, producing oscillation.
                target = self.clamp_position(
                    joint,
                    self._smooth_command[joint] + units,
                )
                lower = self._smooth_command[joint] - self.SMOOTH_TARGET_LEAD
                upper = self._smooth_command[joint] + self.SMOOTH_TARGET_LEAD
                self._smooth_target[joint] = max(lower, min(upper, target))
            accepted = {
                joint: round(
                    self.to_degrees(
                        joint, self._smooth_target[joint] - current[joint]
                    ),
                    3,
                )
                for joint in deltas_degrees
            }
        return {
            "ok": True,
            "message": "平滑伺服目标已更新。",
            "tracking": True,
            "accepted_delta_degrees": accepted,
        }

    def stop_smooth_tracking(self) -> None:
        self._smooth_stop.set()
        with self._smooth_lock:
            thread = self._smooth_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=1.0)
        with self._smooth_lock:
            if self._smooth_thread is thread:
                self._smooth_thread = None
                self._smooth_target.clear()
                self._smooth_command.clear()
                self._smooth_velocity.clear()

    def _smooth_follow_error_exceeded(self, since: float | None, now: float) -> tuple[bool, float | None]:
        """Return (trip, new_since) after comparing command and measured pose."""
        with self._smooth_lock:
            command = dict(self._smooth_command)
        if not command:
            return False, None
        try:
            measured = self.backend.get_positions()
        except Exception:
            LOGGER.exception("Follow-error check could not read positions")
            return True, since
        worst_joint, worst = None, 0.0
        for joint, value in command.items():
            if joint not in measured:
                continue
            error = abs(self.to_degrees(joint, value - measured[joint]))
            if error > worst:
                worst_joint, worst = joint, error
        if worst <= self.SMOOTH_FOLLOW_ERROR_DEG:
            return False, None
        if since is None:
            return False, now
        if now - since < self.SMOOTH_FOLLOW_ERROR_S:
            return False, since
        self._last_error = (
            f"{worst_joint} 跟随误差 {worst:.1f}° 超过 "
            f"{self.SMOOTH_FOLLOW_ERROR_DEG:.0f}° 持续 "
            f"{self.SMOOTH_FOLLOW_ERROR_S:.1f}s，已停止并保持。"
        )
        LOGGER.error(self._last_error)
        return True, since

    def _smooth_loop(self) -> None:
        period = 1.0 / self.SMOOTH_RATE_HZ
        cycle = 0
        follow_error_since: float | None = None
        while not self._smooth_stop.is_set():
            started = time.monotonic()
            cycle += 1
            if cycle % self.SMOOTH_FOLLOW_CHECK_EVERY == 0:
                trip, follow_error_since = self._smooth_follow_error_exceeded(
                    follow_error_since, started
                )
                if trip:
                    self.halt()
                    break
            with self._smooth_lock:
                target = dict(self._smooth_target)
                command = dict(self._smooth_command)
                velocities = dict(self._smooth_velocity)
            if not target:
                break

            next_positions: dict[str, float] = {}
            next_velocities = dict(velocities)
            for joint, destination in target.items():
                error = destination - command[joint]
                desired_velocity = max(
                    -self.SMOOTH_MAX_VELOCITY,
                    min(self.SMOOTH_MAX_VELOCITY, error * 8.0),
                )
                max_change = self.SMOOTH_ACCELERATION * period
                velocity = velocities.get(joint, 0.0)
                velocity += max(
                    -max_change,
                    min(max_change, desired_velocity - velocity),
                )
                if abs(error) <= self.SMOOTH_DEADBAND:
                    velocity = 0.0
                step = velocity * period
                if abs(step) >= abs(error):
                    step = error
                    velocity = 0.0
                if abs(step) < 1e-6:
                    next_velocities[joint] = velocity
                    continue
                next_positions[joint] = self.clamp_position(
                    joint,
                    command[joint] + step,
                )
                next_velocities[joint] = velocity

            if next_positions:
                try:
                    self.backend.stream_positions(next_positions)
                except Exception:
                    LOGGER.exception("Smooth servo stream failed")
                    self.emergency_stop()
                    break
                with self._smooth_lock:
                    self._smooth_command.update(next_positions)
                    self._smooth_velocity.update(next_velocities)
            else:
                with self._smooth_lock:
                    self._smooth_velocity.update(next_velocities)
            elapsed = time.monotonic() - started
            self._smooth_stop.wait(max(0.001, period - elapsed))

    def move_joint(self, joint: str, delta_degrees: float) -> dict[str, object]:
        self.stop_smooth_tracking()
        if joint not in JOINTS:
            raise RobotError(f"未知关节 {joint!r}")
        requested = float(delta_degrees)
        if not math.isfinite(requested):
            raise RobotError("关节增量必须是有限数值。")
        requested = max(
            -self.settings.max_tool_delta_degrees,
            min(self.settings.max_tool_delta_degrees, requested),
        )
        requested_units = self.to_units(joint, requested)

        with self._lock:
            self._ensure_ready()
            start = self.backend.get_positions()
            target = self.clamp_position(joint, start[joint] + requested_units)
            actual_units = target - start[joint]
            if abs(actual_units) < 1e-6:
                return self._motion_result(start, joint, 0.0, False, "关节已到达安全边界。")

            steps = max(1, math.ceil(abs(actual_units) / 2.0))
            for step in range(1, steps + 1):
                if self._stop.is_set():
                    self._interrupt_hardware()
                    raise RobotError("运动已由急停中断。")
                positions = {joint: start[joint] + actual_units * step / steps}
                self.backend.send_positions(positions)
                time.sleep(0.08)

            final = self.backend.get_positions()
            actual_degrees = self.to_degrees(joint, actual_units)
            return self._motion_result(final, joint, actual_degrees, False, "关节运动完成。")

    def move_joints(self, deltas_degrees: dict[str, float]) -> dict[str, object]:
        """Apply a small simultaneous joint correction for visual servoing."""
        self.stop_smooth_tracking()
        if not deltas_degrees:
            raise RobotError("关节修正不能为空。")
        if any(joint not in JOINTS for joint in deltas_degrees):
            raise RobotError("包含未知关节。")
        clean: dict[str, float] = {}
        for joint, value in deltas_degrees.items():
            if joint == "gripper":
                raise RobotError("视觉伺服接口不能直接控制夹爪。")
            requested = float(value)
            if not math.isfinite(requested):
                raise RobotError("关节增量必须是有限数值。")
            requested = max(
                -self.settings.max_tool_delta_degrees,
                min(self.settings.max_tool_delta_degrees, requested),
            )
            if abs(requested) >= 1e-4:
                clean[joint] = requested
        if not clean:
            return {
                "ok": True,
                "message": "修正量位于死区内。",
                "positions": self.positions(),
                "applied_degrees": {},
            }

        with self._lock:
            self._ensure_ready()
            start = self.backend.get_positions()
            target = dict(start)
            requested_units = {
                joint: self.to_units(joint, delta)
                for joint, delta in clean.items()
            }
            for joint, delta in requested_units.items():
                target[joint] = self.clamp_position(joint, start[joint] + delta)
            actual_units = {
                joint: target[joint] - start[joint] for joint in requested_units
            }
            largest = max(abs(value) for value in actual_units.values())
            if largest < 1e-6:
                return {
                    "ok": True,
                    "message": "修正量已到达安全边界。",
                    "positions": {
                        key: round(value, 2) for key, value in start.items()
                    },
                    "applied_degrees": {},
                }

            steps = max(1, math.ceil(largest / 1.0))
            steps = min(steps, 8)
            for step in range(1, steps + 1):
                if self._stop.is_set():
                    self._interrupt_hardware()
                    raise RobotError("视觉伺服已由急停中断。")
                ratio = step / steps
                positions = {
                    joint: start[joint] + actual_units[joint] * ratio
                    for joint in actual_units
                }
                self.backend.send_positions(positions)
                time.sleep(0.06)
            time.sleep(0.12)
            final = self.backend.get_positions()
            applied = {
                joint: round(self.to_degrees(joint, final[joint] - start[joint]), 3)
                for joint in actual_units
            }
            if all(abs(value) < 0.15 for value in applied.values()):
                return {
                    "ok": False,
                    "message": "目标已发送，但关节位置没有发生变化。",
                    "positions": {
                        key: round(value, 2) for key, value in final.items()
                    },
                    "applied_degrees": applied,
                }
            return {
                "ok": True,
                "message": "视觉伺服修正完成。",
                "positions": {key: round(value, 2) for key, value in final.items()},
                "applied_degrees": applied,
            }

    def move_to_pose(self, name: str) -> dict[str, object]:
        self.stop_smooth_tracking()
        pose = self.poses.load().get(name)
        if pose is None:
            known = ", ".join(self.poses.names()) or "无"
            raise RobotError(f"未知姿态 {name!r}。已校准姿态：{known}")

        with self._lock:
            self._ensure_ready()
            start = self.backend.get_positions()
            target = {joint: self.clamp_position(joint, value) for joint, value in pose.items()}
            largest_units = max(abs(target[joint] - start[joint]) for joint in JOINTS)
            steps = max(1, math.ceil(largest_units / 3.0))
            steps = min(steps, 60)
            for step in range(1, steps + 1):
                if self._stop.is_set():
                    self._interrupt_hardware()
                    raise RobotError("姿态运动已由急停中断。")
                ratio = step / steps
                positions = {
                    joint: start[joint] + (target[joint] - start[joint]) * ratio
                    for joint in JOINTS
                }
                self.backend.send_positions(positions)
                time.sleep(0.06)
            final = self.backend.get_positions()
            largest_degrees = max(
                abs(self.to_degrees(joint, target[joint] - start[joint]))
                for joint in JOINTS
            )
            return self._motion_result(
                final, None, largest_degrees, False, f"已到达姿态 {name}。"
            )

    def set_gripper(self, open_percent: float) -> dict[str, object]:
        self.stop_smooth_tracking()
        value = max(0.0, min(100.0, float(open_percent)))
        with self._lock:
            self._ensure_ready()
            start = self.backend.get_positions()
            steps = max(1, math.ceil(abs(value - start["gripper"]) / 4.0))
            for step in range(1, steps + 1):
                if self._stop.is_set():
                    self._interrupt_hardware()
                    raise RobotError("夹爪运动已由急停中断。")
                positions = {
                    "gripper": start["gripper"]
                    + (value - start["gripper"]) * step / steps
                }
                self.backend.send_positions(positions)
                time.sleep(0.06)
            final = self.backend.get_positions()
            return self._motion_result(final, "gripper", value - start["gripper"], False, "夹爪已调整。")

    GUIDED = tuple(j for j in JOINTS if j != "gripper")

    def start_guiding(self) -> None:
        """Let the operator place the arm by hand; the gripper keeps its hold."""
        self.stop_smooth_tracking()
        with self._lock:
            self._ensure_ready()
            self.backend.relax(self.GUIDED)
            self._teaching = self._guiding = True
        LOGGER.warning("Guiding: torque off except the gripper")

    def guided_positions(self) -> dict[str, float]:
        with self._lock:
            return self.backend.get_positions()

    def finish_guiding(self) -> None:
        with self._lock:
            if not self._guiding:
                return
            if self._stop.is_set():
                self._torque_off = True  # "恢复" must turn the limp joints back on
            else:
                self.backend.tighten(self.GUIDED)
            self._teaching = self._guiding = False
        LOGGER.warning("Guiding ended")

    @property
    def guiding(self) -> bool:
        return self._guiding

    GRIP_STEP = 2.0  # units per step while closing
    GRIP_LAG = 6.0  # goal ahead of the jaw by this much: it is touching something
    GRIP_THIN = 2.5  # jaws this far open at goal 0: something thin is in there
    GRIP_SQUEEZE = 8.0  # final goal this far past contact; not fully closed, the
    # servo would stall at full current and sag the 5 V supply

    def grip(self) -> dict[str, object]:
        """Close until the jaws meet something, then keep squeezing gently."""
        self.stop_smooth_tracking()
        with self._lock:
            self._ensure_ready()
            present = self.backend.get_positions()["gripper"]
            command, touching = present, 0
            while touching < 2:
                if self._stop.is_set():
                    self._interrupt_hardware()
                    raise RobotError("夹爪运动已由停止中断。")
                if command <= 0.0:
                    if present >= self.GRIP_THIN:
                        break  # a thin thing, like a pen
                    self.grip_goal = None
                    return {"ok": True, "held": False, "message": "夹爪合上了，没夹到东西。"}
                command = max(0.0, command - self.GRIP_STEP, present - self.GRIP_SQUEEZE)
                self.backend.send_positions({"gripper": command})
                time.sleep(0.08)
                present = self.backend.get_positions()["gripper"]
                touching = touching + 1 if present - command >= self.GRIP_LAG else 0
            # A pen (jaws nearly shut) gets half the push: a rubber band holds it too,
            # and a straining gripper takes current the moving arm needs.
            self.grip_goal = max(present / 2, present - self.GRIP_SQUEEZE)
            self.backend.send_positions({"gripper": self.grip_goal})
            LOGGER.info("Grip: touching at %.1f, goal %.1f", present, self.grip_goal)
            return {"ok": True, "held": True, "message": "夹紧了。"}

    def release(self, open_percent: float = 60.0) -> dict[str, object]:
        self.grip_goal = None
        start = self.positions()["gripper"]
        return self.set_gripper(max(start, open_percent))

    def halt(self) -> None:
        """Latched stop that keeps torque on and holds the current pose."""
        self._smooth_stop.set()
        self._stop.set()
        self.stop_smooth_tracking()
        with self._lock:
            if self._connected and not self._torque_off:
                try:
                    self.backend.freeze()
                except Exception:
                    LOGGER.exception("Freeze failed during halt; removing torque")
                    self._torque_off = True
                    try:
                        self.backend.hold()
                    except Exception:
                        LOGGER.exception("Torque off also failed")
        LOGGER.warning("SO101 halted and holding position")

    def emergency_stop(self) -> None:
        """Latched stop that removes torque. Loaded joints will drop."""
        self.grip_goal = None  # whatever it held falls out
        self._torque_off = True
        self._smooth_stop.set()
        self._stop.set()
        with self._lock:
            if self._connected:
                try:
                    self.backend.hold()
                except Exception:
                    LOGGER.exception("Hold command failed during emergency stop")
        LOGGER.warning("SO101 emergency stop triggered")

    def resume_from_emergency(self) -> dict[str, object]:
        with self._lock:
            if not self._connected:
                raise RobotError("机械臂尚未连接。")
            if self._torque_off:
                self.backend.resume()
                message = "机械臂已恢复力矩，并保持当前位置。"
            else:
                message = "已解除停止，机械臂保持当前位置。"
            self._torque_off = False
            self._stop.clear()
            self._last_error = None
        return {
            "ok": True,
            "message": message,
            "stopped": False,
        }

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def save_current_pose(self, name: str) -> dict[str, float]:
        return self.poses.save(name, self.positions())

    def _motion_result(
        self,
        positions: dict[str, float],
        joint: str | None,
        delta: float,
        refresh_image: bool,
        message: str,
    ) -> dict[str, object]:
        return {
            "ok": True,
            "message": message,
            "joint": joint,
            "delta_degrees": round(delta, 2),
            "positions": {key: round(value, 2) for key, value in positions.items()},
            "refresh_image": refresh_image,
        }

    def status(self) -> dict[str, object]:
        with self._smooth_lock:
            smooth_tracking = (
                self._smooth_thread is not None and self._smooth_thread.is_alive()
            )
        return {
            "backend": self.settings.backend,
            "connected": self._connected,
            "stopped": self._stop.is_set(),
            "torque_off": self._torque_off,
            "degree_conversion": (
                "calibration" if self._units_per_degree is not None else "fixed"
            ),
            "port": self.settings.port,
            "poses": self.poses.names(),
            "last_error": self._last_error,
            "smooth_tracking": smooth_tracking,
        }

