"""Kinesthetic teaching: record a motion by hand with torque off, replay it by name.

Recording samples joint positions while the operator moves the arm with torque
disabled. The trajectory is smoothed, idle head/tail trimmed, and stored as JSON
(joint values only, no camera data). Playback first approaches the start pose
slowly, then streams the frames with every joint clamped to its configured
limits and to a per-tick speed limit, checking the latched stop on every tick.
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .robot import JOINTS, RobotError, LOGGER

if TYPE_CHECKING:
    from .robot import ArmController

RECORD_RATE_HZ = 30.0
MAX_RECORD_SECONDS = 60.0
MIN_FRAMES = 5
SMOOTH_WINDOW = 5
IDLE_THRESHOLD_UNITS = 1.0
PLAY_RATE_HZ = 30.0
# Real-degree speed caps. Playback never exceeds these, even if the
# demonstration was faster; it is stretched in time instead.
PLAY_MAX_DEG_PER_S = 80.0
APPROACH_MAX_DEG_PER_S = 30.0
MAX_NAME_LENGTH = 32


def _frame_at(frames: list[dict[str, float]], position: float) -> dict[str, float]:
    lo = int(position)
    hi = min(len(frames) - 1, lo + 1)
    frac = position - lo
    return {j: frames[lo][j] + (frames[hi][j] - frames[lo][j]) * frac for j in JOINTS}


def clean_name(name: str) -> str:
    cleaned = " ".join(str(name).split())
    if not cleaned or len(cleaned) > MAX_NAME_LENGTH:
        raise RobotError(f"技能名称必须为 1 到 {MAX_NAME_LENGTH} 个字符。")
    return cleaned


def smooth_frames(frames: list[dict[str, float]], window: int = SMOOTH_WINDOW) -> list[dict[str, float]]:
    """Centered moving average; endpoints use the frames that exist."""
    if window <= 1 or len(frames) < 3:
        return [dict(frame) for frame in frames]
    half = window // 2
    result = []
    for index in range(len(frames)):
        lo, hi = max(0, index - half), min(len(frames), index + half + 1)
        span = frames[lo:hi]
        result.append({joint: sum(f[joint] for f in span) / len(span) for joint in frames[index]})
    return result


def trim_idle(frames: list[dict[str, float]], threshold: float = IDLE_THRESHOLD_UNITS) -> list[dict[str, float]]:
    """Drop the motionless lead-in and tail, keeping a few frames of margin."""
    if len(frames) < 2:
        return list(frames)

    def moved(a: dict[str, float], b: dict[str, float]) -> bool:
        return max(abs(a[j] - b[j]) for j in a) > threshold

    first, last = frames[0], frames[-1]
    start = next((i for i, f in enumerate(frames) if moved(f, first)), None)
    if start is None:
        return [frames[0]]
    end = next(i for i in range(len(frames) - 1, -1, -1) if moved(frames[i], last))
    margin = 3
    return frames[max(0, start - margin): min(len(frames), end + margin + 1)]


class SkillStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()

    def _read(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RobotError(f"技能文件无法读取：{exc}") from exc

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._read())

    def load(self, name: str) -> dict:
        with self._lock:
            skills = self._read()
        skill = skills.get(clean_name(name))
        if skill is None:
            known = "、".join(sorted(skills)) or "无"
            raise RobotError(f"没有名为 {name!r} 的技能。已有技能：{known}")
        frames = skill.get("frames") or []
        if len(frames) < 1 or not all(set(JOINTS) <= set(frame) for frame in frames):
            raise RobotError(f"技能 {name!r} 数据不完整。")
        return skill

    def save(self, name: str, frames: list[dict[str, float]], rate_hz: float) -> dict:
        skill = {
            "rate_hz": rate_hz,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_s": round(len(frames) / rate_hz, 2),
            "frames": [{j: round(float(f[j]), 3) for j in JOINTS} for f in frames],
        }
        with self._lock:
            skills = self._read()
            skills[clean_name(name)] = skill
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(skills, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            temporary.replace(self.path)
        return skill

    def delete(self, name: str) -> None:
        with self._lock:
            skills = self._read()
            if skills.pop(clean_name(name), None) is None:
                raise RobotError(f"没有名为 {name!r} 的技能。")
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(skills, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            temporary.replace(self.path)


def _only_gripper(frames: list[dict[str, float]]) -> bool:
    """The motion is the jaws opening and closing and nothing else."""
    spans = {j: max(f[j] for f in frames) - min(f[j] for f in frames) for j in JOINTS}
    return spans["gripper"] > 10.0 and all(span < 2.0 for joint, span in spans.items() if joint != "gripper")


class SkillTeacher:
    """Teach-by-demonstration on top of an ArmController."""

    def __init__(self, arm: "ArmController", store: SkillStore):
        self.arm = arm
        self.store = store
        self._state_lock = threading.Lock()
        self._recording = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames: list[dict[str, float]] = []
        self._started_s = 0.0
        self._error: str | None = None
        # A watched motion waits here until the operator saves or discards it.
        self._draft: dict | None = None

    @property
    def teaching(self) -> bool:
        return self._recording.is_set()

    def status(self) -> dict[str, object]:
        with self._state_lock:
            frames = len(self._frames)
        return {
            "teaching": self.teaching,
            "frames": frames,
            "elapsed_s": round(time.monotonic() - self._started_s, 1) if self.teaching else 0.0,
            "error": self._error,
            "skills": self.store.names(),
            "draft": (
                {"kind": self._draft["kind"], "duration_s": self._draft["duration_s"]} if self._draft else None
            ),
        }

    def start(self) -> dict[str, object]:
        """Remove torque and start sampling. The operator must support the arm."""
        if self.teaching:
            raise RobotError("已经在示教中。")
        arm = self.arm
        arm.stop_smooth_tracking()
        with arm._lock:
            arm._ensure_ready()
            arm.backend.hold()
            arm._torque_off = True
            arm._teaching = True
            first = arm.backend.get_positions()
        with self._state_lock:
            self._frames = [first]
            self._error = None
        self._started_s = time.monotonic()
        self._recording.set()
        self._thread = threading.Thread(target=self._record_loop, name="so101-teach", daemon=True)
        self._thread.start()
        LOGGER.warning("Teaching started: torque off, operator moves the arm")
        return {"ok": True, "message": "示教开始：已卸力，请扶住机械臂并手动示范动作。"}

    def _record_loop(self) -> None:
        period = 1.0 / RECORD_RATE_HZ
        arm = self.arm
        while self._recording.is_set():
            started = time.monotonic()
            if started - self._started_s > MAX_RECORD_SECONDS:
                self._error = f"示教超过 {MAX_RECORD_SECONDS:.0f} 秒，已自动停止采样。"
                break
            if arm._stop.is_set():
                self._error = "示教期间触发了停止，采样已结束。"
                break
            try:
                with arm._lock:
                    sample = arm.backend.get_positions()
            except Exception as exc:  # keep teaching state consistent
                LOGGER.exception("Teaching sample failed")
                self._error = f"读取关节位置失败：{exc}"
                break
            with self._state_lock:
                self._frames.append(sample)
            time.sleep(max(0.0, period - (time.monotonic() - started)))

    def _finish_recording(self) -> list[dict[str, float]]:
        self._recording.clear()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None
        with self._state_lock:
            frames, self._frames = self._frames, []
        arm = self.arm
        with arm._lock:
            arm._teaching = False
            if arm._connected and not arm._stop.is_set():
                # Re-enable torque holding wherever the operator left the arm.
                arm.backend.resume()
                arm._torque_off = False
        return frames

    def stop(self, name: str) -> dict[str, object]:
        skill_name = clean_name(name)
        if not self.teaching and not self._frames:
            raise RobotError("当前没有在示教。")
        raw = self._finish_recording()
        frames = trim_idle(smooth_frames(raw))
        if len(frames) < MIN_FRAMES:
            raise RobotError("示教动作太短或几乎没有移动，未保存。")
        skill = self.store.save(skill_name, frames, RECORD_RATE_HZ)
        LOGGER.warning("Skill %r saved: %d frames", skill_name, len(frames))
        return {
            "ok": True,
            "message": f"已学会技能“{skill_name}”，时长 {skill['duration_s']} 秒。",
            "name": skill_name,
            "frames": len(frames),
            "duration_s": skill["duration_s"],
        }

    def stop_to_draft(self) -> dict[str, object]:
        """End a hand-guided demonstration and keep it as the unsaved draft."""
        if not self.teaching and not self._frames:
            raise RobotError("当前没有在手把手示教。")
        frames = trim_idle(smooth_frames(self._finish_recording()))
        if len(frames) < MIN_FRAMES:
            raise RobotError("示教动作太短或几乎没有移动，没有录上。")
        return self._keep_draft(frames, "taught")

    def cancel(self) -> dict[str, object]:
        if not self.teaching and not self._frames:
            return {"ok": True, "message": "当前没有在示教。"}
        self._finish_recording()
        return {"ok": True, "message": "示教已取消，未保存。"}

    def learn_from_watching(self, name: str, samples, hand_ratio: float, draft: bool = False) -> dict[str, object]:
        """Save a skill retargeted from a watched hand motion (see imitation.py)."""
        from .imitation import MIN_HAND_RATIO, retarget

        skill_name = clean_name(name)
        if self.teaching:
            raise RobotError("示教中不能学习观察到的动作。")
        if hand_ratio < MIN_HAND_RATIO:
            raise RobotError(
                f"只有 {hand_ratio:.0%} 的画面看到了手，请让手一直留在画面里再试。"
            )
        arm = self.arm
        base = arm.positions()
        frames = retarget(samples, base, arm.to_units, arm.clamp_position, rate_hz=RECORD_RATE_HZ)
        if draft:
            return self._keep_draft(frames, "hand")
        skill = self.store.save(skill_name, frames, RECORD_RATE_HZ)
        return {
            "ok": True,
            "message": f"看会了动作“{skill_name}”，时长 {skill['duration_s']} 秒。",
            "name": skill_name,
            "frames": len(frames),
            "duration_s": skill["duration_s"],
        }

    def learn_arm_from_watching(
        self,
        name: str,
        samples,
        visible_ratio: float,
        side: str = "right",
        mirror: bool = True,
        draft: bool = False,
    ) -> dict[str, object]:
        """Save a skill retargeted from a watched arm motion (see imitation.py)."""
        from .imitation import MIN_ARM_RATIO, ArmGains, retarget_arm

        skill_name = clean_name(name)
        if self.teaching:
            raise RobotError("示教中不能学习观察到的动作。")
        if visible_ratio < MIN_ARM_RATIO:
            raise RobotError(
                f"只有 {visible_ratio:.0%} 的画面看清了手臂，请让肩、肘、手腕都留在画面里再试。"
            )
        arm = self.arm
        base = arm.positions()
        # The operator's right arm is on the image left; + pan turns toward
        # image right, so mirror the right arm with a negative turn.
        turn = 0.0
        if mirror:
            turn = ArmGains().mirror_turn_deg * (-1.0 if side == "right" else 1.0)
        frames = retarget_arm(
            samples, base, arm.to_units, arm.clamp_position, rate_hz=RECORD_RATE_HZ, turn_deg=turn
        )
        if draft:
            return self._keep_draft(frames, "arm")
        skill = self.store.save(skill_name, frames, RECORD_RATE_HZ)
        return {
            "ok": True,
            "message": f"看会了手臂动作“{skill_name}”，时长 {skill['duration_s']} 秒。",
            "name": skill_name,
            "frames": len(frames),
            "duration_s": skill["duration_s"],
        }

    def learn_grip_from_watching(self, samples) -> dict[str, object]:
        """Draft in which the jaws open and close like the watched fingers did."""
        from .imitation import retarget_grip

        if self.teaching:
            raise RobotError("示教中不能学习观察到的动作。")
        arm = self.arm
        return self._keep_draft(retarget_grip(samples, arm.positions(), arm.clamp_position, rate_hz=RECORD_RATE_HZ), "grip")

    def _keep_draft(self, frames: list[dict[str, float]], kind: str) -> dict[str, object]:
        duration = round(len(frames) / RECORD_RATE_HZ, 2)
        self._draft = {
            "kind": kind,
            "rate_hz": RECORD_RATE_HZ,
            "duration_s": duration,
            "frames": [{j: float(f[j]) for j in JOINTS} for f in frames],
        }
        what = {"arm": "手臂动作", "hand": "手的动作", "taught": "你教的动作", "grip": "夹爪开合"}.get(kind, "动作")
        return {"ok": True, "message": f"录好了{what}，时长 {duration} 秒，还没保存。", "kind": kind, "duration_s": duration}

    def _require_draft(self) -> dict:
        if self._draft is None:
            raise RobotError("还没有录好的新动作。")
        return self._draft

    def play_draft(self, speed: float = 1.0) -> dict[str, object]:
        return self.play("新动作", speed, _skill=self._require_draft())

    def save_draft(self, name: str) -> dict[str, object]:
        draft = self._require_draft()
        skill_name = clean_name(name)
        if skill_name in self.store.names():
            raise RobotError(f"动作库里已经有“{skill_name}”，换个名字吧。")
        skill = self.store.save(skill_name, draft["frames"], draft["rate_hz"])
        self._draft = None
        return {"ok": True, "message": f"已存入动作库：“{skill_name}”。", "name": skill_name, "duration_s": skill["duration_s"]}

    def discard_draft(self) -> dict[str, object]:
        self._draft = None
        return {"ok": True, "message": "已丢弃这次录制。"}

    def play(self, name: str, speed: float = 1.0, *, _skill: dict | None = None) -> dict[str, object]:
        if self.teaching:
            raise RobotError("示教中不能回放。")
        speed = float(speed)
        if not math.isfinite(speed) or not 0.1 <= speed <= 1.0:
            raise RobotError("回放速度必须在 0.1 到 1.0 之间。")
        skill = _skill if _skill is not None else self.store.load(name)
        watch = skill.get("watch")  # called with (commanded, real) positions on the way
        arm = self.arm
        frames = [{j: arm.clamp_position(j, f[j]) for j in JOINTS} for f in skill["frames"]]
        rate = float(skill.get("rate_hz", RECORD_RATE_HZ))
        period = 1.0 / PLAY_RATE_HZ
        arm.stop_smooth_tracking()
        with arm._lock:
            arm._ensure_ready()
            current = arm.backend.get_positions()
            if arm.grip_goal is not None and _only_gripper(frames):
                raise RobotError("夹爪里还夹着东西，张开会掉。先说“松开”把东西拿走，再播放。")
            if arm.grip_goal is not None:  # don't drop what the gripper holds
                current["gripper"] = arm.grip_goal
                frames = [{**f, "gripper": arm.grip_goal} for f in frames]
            approach_ticks = self._approach(current, frames[0], period)
            # Resample to the playback clock at the requested speed.
            total = len(frames) - 1
            step_in_frames = speed * rate / PLAY_RATE_HZ
            command = dict(frames[0])
            position = 0.0
            ticks = 0
            max_deg_per_s = PLAY_MAX_DEG_PER_S * speed
            # Time-out bound covers both the nominal time and the time the
            # speed cap needs for the whole path.
            path_deg = sum(
                max(abs(frames[k + 1][j] - frames[k][j]) / max(arm.to_units(j, 1.0), 1e-9) for j in JOINTS)
                for k in range(total)
            )
            limit_ticks = (
                (total / max(step_in_frames, 1e-6) + path_deg / max_deg_per_s * PLAY_RATE_HZ) * 2
                + PLAY_RATE_HZ * 10
            )
            while True:
                # Advance the playhead, but slow it down when the next target
                # would need more than the speed cap: fast demonstrations are
                # stretched in time and keep their amplitude, instead of the
                # limiter cutting the corners off every swing.
                advance = step_in_frames
                for _ in range(4):
                    target = _frame_at(frames, min(float(total), position + advance))
                    ratio = self._speed_ratio(command, target, max_deg_per_s, period)
                    if ratio <= 1.0:
                        break
                    advance /= ratio
                position = min(float(total), position + advance)
                target = _frame_at(frames, position)
                command = self._limited_step(command, target, max_deg_per_s, period)
                self._tick(command, period)
                ticks += 1
                if watch is not None and ticks % 3 == 0:
                    watch(command, arm.backend.get_positions())
                if position >= total and all(abs(command[j] - frames[-1][j]) < 1e-6 for j in JOINTS):
                    break
                if ticks > limit_ticks:
                    raise RobotError("回放超时，已停止。")
            final = arm.backend.get_positions()
        return {
            "ok": True,
            "message": f"已完成技能“{clean_name(name)}”。",
            "approach_s": round(approach_ticks * period, 2),
            "play_s": round(ticks * period, 2),
            "positions": {k: round(v, 2) for k, v in final.items()},
        }

    def _approach(self, current: dict[str, float], start: dict[str, float], period: float) -> int:
        command = {j: current[j] for j in JOINTS}
        ticks = 0
        while any(abs(command[j] - start[j]) > 1e-6 for j in JOINTS):
            command = self._limited_step(command, start, APPROACH_MAX_DEG_PER_S, period)
            self._tick(command, period)
            ticks += 1
            if ticks > PLAY_RATE_HZ * 30:
                raise RobotError("移动到技能起点超时，已停止。")
        return ticks

    def _speed_ratio(
        self, command: dict[str, float], target: dict[str, float], deg_per_s: float, period: float
    ) -> float:
        arm = self.arm
        worst = 0.0
        for joint in JOINTS:
            max_units = arm.to_units(joint, deg_per_s * period)
            if max_units > 0:
                worst = max(worst, abs(target[joint] - command[joint]) / max_units)
        return worst

    def _limited_step(
        self, command: dict[str, float], target: dict[str, float], deg_per_s: float, period: float
    ) -> dict[str, float]:
        arm = self.arm
        result = {}
        for joint in JOINTS:
            max_units = arm.to_units(joint, deg_per_s * period)
            delta = max(-max_units, min(max_units, target[joint] - command[joint]))
            result[joint] = arm.clamp_position(joint, command[joint] + delta)
        return result

    def _tick(self, command: dict[str, float], period: float) -> None:
        arm = self.arm
        if arm._stop.is_set():
            arm._interrupt_hardware()
            raise RobotError("技能回放已由停止中断。")
        try:
            arm.backend.send_positions(command)
        except Exception as exc:
            # A servo fault mid-motion (e.g. an input-voltage error): stop,
            # hold what we can, and report instead of a bare server error.
            message = f"回放中舵机通信失败，已停止并保持：{exc}"
            arm._last_error = message
            arm.halt()
            raise RobotError(message) from exc
        time.sleep(period)
