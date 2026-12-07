from pathlib import Path

import numpy as np
import pytest

from jarvis.robot.camera import CameraError, rotate_frame
from jarvis.robot.config import load_settings

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "run_midterm_demo.ps1"


def test_demo_launcher_passes_vertical_sign_defaulting_to_one() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "[int]$VerticalSign = 1" in text
    assert "--vertical-sign $VerticalSign" in text


def test_rotate_frame_180_flips_both_axes() -> None:
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[0, 0] = 255  # top-left marker
    rotated = rotate_frame(frame, 180)
    assert rotated[1, 2].tolist() == [255, 255, 255]
    assert rotated[0, 0].tolist() == [0, 0, 0]
    assert rotate_frame(frame, 0) is frame
    with pytest.raises(CameraError):
        rotate_frame(frame, 90)


def test_robot_config_camera_rotation_is_valid() -> None:
    settings = load_settings(ROOT / "config.robot.toml")
    assert settings.camera.rotate in (0, 180)
