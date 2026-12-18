"""Idle face following: 小贾 looks at the person while nothing else is going on.

The midterm demo's face tracker runs as a child process (perception venv) and
sends small corrections to /api/servo/smooth, plus the live preview on port
8768. This module owns that process and the gate in front of the endpoint:
corrections are ignored (and smooth tracking stopped) whenever 小贾 is busy,
was told not to look, or has just been sent somewhere and should stay there for
a while. The tracker itself never knows; it simply keeps proposing.
"""

from __future__ import annotations

import logging
import os
import secrets
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from .watcher import find_perception_python

LOGGER = logging.getLogger(__name__)

# The midterm "Smooth" preset, face only (no pointing moves).
TRACKER_ARGS = [
    "--source", "http://127.0.0.1:8000/api/frame",
    "--headless",
    "--web-preview", "8768",
    "--web-host", "127.0.0.1",
    "--demo-title", "JARVIS 小贾",
    "--face-confidence", "0.6",
    "--hand-confidence", "0.35",
    "--vertical-sign", "1",
    "--servo-execute",
    "--servo-rate-hz", "10",
    "--servo-pan-gain", "8",
    "--servo-deadband", "0.07",
    "--servo-vertical-rate-hz", "10",
    "--servo-step-deg", "3",
    "--servo-max-step", "3",
    "--servo-vertical-max-step", "3",
    "--servo-vertical-min-step", "0",
    "--servo-vertical-deadband", "0.06",
    "--servo-vertical-joint", "wrist_flex",
    "--enable-vertical-servo",
    "--allow-experimental-vertical",
]

STAY_AFTER_MOTION_S = 3.0  # after a gesture that returns home
STAY_AFTER_LOOK_S = 60.0  # after "向左转"/"看看那边": stay there this long


class FaceFollower:
    def __init__(self, root: Path, busy: Callable[[], bool], *, command: list[str] | None = None):
        self.root = Path(root)
        self.busy = busy
        self._command = command
        self.wanted = True  # "别看我了" turns this off, "看着我" back on
        self._hold_until = 0.0
        # Only our own child may steer: a tracker left over from an earlier
        # service (or the midterm script) does not know this token.
        self.token = secrets.token_hex(8)
        self.searching = False  # search_for_face owns the base meanwhile
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    # --- the gate -------------------------------------------------------------
    def hold(self, seconds: float = STAY_AFTER_MOTION_S) -> None:
        """Don't follow for a while (a task is starting, or just went somewhere)."""
        with self._lock:
            self._hold_until = max(self._hold_until, time.monotonic() + seconds)

    def resume(self) -> None:
        with self._lock:
            self.wanted = True
            self._hold_until = 0.0

    def pause(self) -> None:
        with self._lock:
            self.wanted = False

    def allowed(self) -> bool:
        if not self.wanted or self.searching:
            return False
        if self.busy():
            self.hold()  # and a moment more once the task ends
            return False
        with self._lock:
            return time.monotonic() >= self._hold_until

    # --- the child process ----------------------------------------------------
    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> str | None:
        """Start the tracker; returns an error message instead of raising."""
        if self.running:
            return None
        command = self._command
        if command is None:
            python = find_perception_python(self.root)
            if python is None:
                return "找不到 .venv_perception，人脸跟踪没有启动。"
            endpoint = f"http://127.0.0.1:8000/api/servo/smooth?follow={self.token}"
            command = [str(python), "-m", "jarvis.perception.cli", *TRACKER_ARGS, "--servo-endpoint", endpoint]
        env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONIOENCODING="utf-8")
        log = open(self.root / "face_follow.log", "w", encoding="utf-8")  # aggregate status only
        try:
            self._process = subprocess.Popen(command, cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            log.close()
            return f"人脸跟踪启动失败：{exc}"
        LOGGER.info("Face follower started (pid %s)", self._process.pid)
        return None

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    def status(self) -> dict:
        return {
            "running": self.running,
            "wanted": self.wanted,
            "following": self.running and self.allowed(),
        }


# --- "小贾！" with nobody in view: turn around until a face shows up ----------------

SEARCH_PAN_DEG = (-35.0, 35.0, -70.0, 70.0, 0.0)  # targets relative to where the call came in
LOOK_TIME_S = 1.0


def face_visible(url: str = "http://127.0.0.1:8768/api/latest") -> bool:
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=1.0) as response:
            return int(json.load(response).get("face_count") or 0) > 0
    except Exception:
        return False


def search_for_face(
    follower: FaceFollower,
    move: Callable[[dict], None],
    *,
    visible: Callable[[], bool] = face_visible,
    stopped: Callable[[], bool] = lambda: False,
    look_time_s: float = LOOK_TIME_S,
) -> bool:
    """Sweep the base left and right; hand over to face following once a face is seen."""
    follower.searching = True
    try:
        here = 0.0
        for target in (0.0, *SEARCH_PAN_DEG):
            if stopped():
                return False
            if target != here:
                move({"shoulder_pan": target - here})
                here = target
            deadline = time.monotonic() + look_time_s
            while time.monotonic() < deadline:
                if visible():
                    return True
                time.sleep(0.1)
        return False
    finally:
        follower.searching = False
        follower.resume()
