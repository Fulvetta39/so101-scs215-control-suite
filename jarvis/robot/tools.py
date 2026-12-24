from __future__ import annotations

import json
import threading
from dataclasses import dataclass

from .camera import CameraService
from .robot import ArmController, RobotError


@dataclass(slots=True)
class ToolEvent:
    tool: str
    arguments: dict
    ok: bool
    message: str
    refresh_image: bool = False

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "arguments": self.arguments,
            "ok": self.ok,
            "message": self.message,
        }


class ArmToolbox:
    def __init__(
        self,
        arm: ArmController,
        camera: CameraService,
        max_turn_motion_degrees: float,
        teacher=None,
        watcher=None,
    ):
        self.arm = arm
        self.camera = camera
        # Action library (skills.SkillTeacher) and "watch me" runner (watcher.WatchRunner).
        self.teacher = teacher
        self.watcher = watcher
        self.max_turn_motion_degrees = max_turn_motion_degrees
        self._motion_used = 0.0
        self._lock = threading.Lock()
        self.events: list[ToolEvent] = []

    def begin_turn(self) -> None:
        with self._lock:
            self._motion_used = 0.0
            self.events = []

    def _reserve_motion(self, distance: float) -> None:
        if self._motion_used + distance > self.max_turn_motion_degrees + 1e-6:
            raise RobotError(
                f"本轮累计动作 {self._motion_used + distance:.1f}° 超过安全上限 "
                f"{self.max_turn_motion_degrees:.1f}°。请观察并分下一轮继续。"
            )

    def execute(self, name: str, arguments: dict) -> dict:
        try:
            if name == "move_joint":
                delta = float(arguments["delta_degrees"])
                self._reserve_motion(abs(delta))
                result = self.arm.move_joint(str(arguments["joint"]), delta)
                self._motion_used += abs(float(result["delta_degrees"]))
                event = self._event(name, arguments, result, refresh_image=True)
            elif name == "set_gripper":
                result = self.arm.set_gripper(float(arguments["open_percent"]))
                event = self._event(name, arguments, result, refresh_image=True)
            elif name == "move_to_pose":
                pose_name = str(arguments["pose_name"])
                pose = self.arm.poses.load().get(pose_name)
                if pose is None:
                    raise RobotError(f"没有名为 {pose_name!r} 的校准姿态。")
                current = self.arm.positions()
                largest_degrees = max(
                    abs(self.arm.to_degrees(joint, pose[joint] - current[joint]))
                    for joint in pose
                )
                self._reserve_motion(largest_degrees)
                result = self.arm.move_to_pose(pose_name)
                self._motion_used += abs(float(result["delta_degrees"]))
                event = self._event(name, arguments, result, refresh_image=True)
            elif name == "observe_environment":
                self.camera.jpeg()
                positions = self.arm.positions()
                result = {
                    "ok": True,
                    "message": "已获取最新腕部相机画面。",
                    "positions": positions,
                    "refresh_image": True,
                }
                event = self._event(name, arguments, result, refresh_image=True)
            elif name == "emergency_stop":
                # Spoken "stop" holds the pose; torque-off is web-only.
                self.arm.halt()
                result = {"ok": True, "message": "已停止，机械臂保持当前位置。"}
                event = self._event(name, arguments, result, refresh_image=False)
            elif name == "no_action":
                result = {"ok": True, "message": "不需要动作，直接回答用户。"}
                event = self._event(name, arguments, result, refresh_image=False)
            elif name in LIBRARY_TOOLS:
                result = self._library(name, arguments)
                event = self._event(name, arguments, result, refresh_image=False)
            else:
                raise RobotError(f"未知工具：{name}")
            self.events.append(event)
            result["refresh_image"] = event.refresh_image
            return result
        except Exception as exc:
            result = {"ok": False, "message": str(exc), "refresh_image": False}
            self.events.append(ToolEvent(name, arguments, False, str(exc)))
            return result

    def _library(self, name: str, arguments: dict) -> dict:
        if self.teacher is None or self.watcher is None:
            raise RobotError("动作库未就绪。")
        teacher = self.teacher
        if name == "list_actions":
            draft = teacher.status()["draft"]
            return {
                "ok": True,
                "message": "动作库：" + ("、".join(teacher.store.names()) or "空"),
                "actions": teacher.store.names(),
                "has_unsaved_recording": draft is not None,
            }
        if name == "record_new_action":
            if self.arm.status().get("smooth_tracking"):
                raise RobotError("跟踪还在运行，摄像头会动。请先停止跟踪再录制。")
            teacher.discard_draft()
            self.watcher.start("新动作", "auto")
            return {
                "ok": True,
                "message": "3 秒后开始录 5 秒，请站进画面做动作。录完需要用户说“播放”“存起来”或“重录”。",
            }
        if self.watcher.running:
            raise RobotError("还在录制中，请等录完。")
        if name == "play_new_action":
            return teacher.play_draft(1.0)
        if name == "save_new_action":
            return teacher.save_draft(str(arguments["name"]))
        if name == "discard_new_action":
            return teacher.discard_draft()
        if name == "play_action":
            return teacher.play(str(arguments["name"]), 1.0)
        raise RobotError(f"未知工具：{name}")

    def _event(
        self,
        name: str,
        arguments: dict,
        result: dict,
        refresh_image: bool,
    ) -> ToolEvent:
        return ToolEvent(
            tool=name,
            arguments=arguments,
            ok=bool(result.get("ok")),
            message=str(result.get("message", "")),
            refresh_image=refresh_image,
        )


LIBRARY_TOOLS = {
    "list_actions",
    "record_new_action",
    "play_new_action",
    "save_new_action",
    "discard_new_action",
    "play_action",
}


def tool_result_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)

