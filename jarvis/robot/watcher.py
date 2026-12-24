"""Run the "watch me" perception programs from the robot service.

Perception (MediaPipe) lives in its own environment, .venv_perception, so the
web page cannot call it in-process. This starts the matching program as a
subprocess, one at a time, and keeps only its last few printed lines (the
countdown, an aggregate summary and the save result) for the page to show.
Watching never moves the arm; the program only saves a skill.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Sequence

from .robot import RobotError

LOGGER = logging.getLogger(__name__)

MODES = {
    "auto": "jarvis.perception.watch",
    "hand": "jarvis.perception.imitate",
    "arm": "jarvis.perception.arm_imitate",
}
NOISE_PREFIXES = ("INFO", "WARNING", "W0000", "I0000", "E0000", "Traceback")


def find_perception_python(root: Path) -> Path | None:
    override = os.environ.get("SO101_PERCEPTION_PYTHON")
    if override:
        return Path(override)
    for base in (root, root.parent):
        for rel in (".venv_perception/Scripts/python.exe", ".venv_perception/bin/python"):
            candidate = base / rel
            if candidate.is_file():
                return candidate
    return None


class WatchRunner:
    def __init__(self, root: Path, command: Callable[[str, str], Sequence[str]] | None = None):
        self.root = root
        self._command = command or self._default_command
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._lines: deque[str] = deque(maxlen=8)
        self._mode = ""
        self._name = ""
        self._result: str | None = None

    def _default_command(self, mode: str, name: str) -> list[str]:
        python = find_perception_python(self.root)
        if python is None:
            raise RobotError("找不到 .venv_perception，无法运行看示范学动作。")
        if mode == "auto":
            return [str(python), "-m", MODES[mode], "--countdown", "3"]
        return [str(python), "-m", MODES[mode], "--name", name, "--countdown", "3"]

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, name: str, mode: str) -> dict[str, object]:
        if mode not in MODES:
            raise RobotError("未知的观察模式。")
        with self._lock:
            if self.running:
                raise RobotError("正在观察中，请等这一次结束。")
            env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONIOENCODING="utf-8")
            self._lines.clear()
            self._result = None
            self._mode, self._name = mode, name
            self._process = subprocess.Popen(
                list(self._command(mode, name)),
                cwd=self.root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            threading.Thread(target=self._read, args=(self._process,), daemon=True).start()
        return {"ok": True, "message": "3 秒后开始观察，请在画面里做动作。"}

    def _read(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        tail: deque[str] = deque(maxlen=12)  # unfiltered, for the log on a crash
        for raw in process.stdout:
            line = raw.strip()
            if line:
                tail.append(line[:200])
            if not line or line.startswith(NOISE_PREFIXES) or line.startswith(("File ", "^")):
                continue
            if line.startswith("{"):  # the aggregate summary: for the log, not for the page
                LOGGER.info("watched: %s", line)
                continue
            self._lines.append(line)
            if line.startswith(("看会了", "保存失败", "录好了", "录制失败")) or "请先停止跟踪" in line:
                self._result = line
        process.wait()
        if self._result is None and process.returncode not in (0, None):
            LOGGER.warning("watcher exited %s; last output: %s", process.returncode, " | ".join(tail))
            self._result = "观察程序异常退出。" + (f"（{self._lines[-1]}）" if self._lines else "")

    def status(self) -> dict[str, object]:
        return {
            "running": self.running,
            "mode": self._mode,
            "name": self._name,
            "lines": list(self._lines),
            "result": self._result,
        }

    def stop(self) -> None:
        with self._lock:
            if self.running:
                self._process.terminate()


def python_command(script: str) -> Callable[[str, str], list[str]]:
    """Test helper: run an inline Python script instead of perception."""
    return lambda mode, name: [sys.executable, "-c", script, mode, name]
