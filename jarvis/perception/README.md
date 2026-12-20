# JARVIS 视觉感知

在独立环境 `.venv_perception` 里运行，由机器人服务自动启动，平时不用单独打开。

- `cli.py`：人脸和手势跟踪，把小步修正发给机器人服务；
- `watch.py`、`arm_imitate.py`、`imitate.py`：看人示范，学手臂、手腕和夹爪的动作；
- `opening.py`：判断示范的是不是手指张开和合上；
- `point_dir.py`：手指在画面里的方向；
- `detectors.py`、`geometry.py`、`pipeline.py`、`tracker.py`、`servo.py`：公用部分。

模型放在 `models/`，不进 git。摄像头由机器人服务占用，这里通过 `http://127.0.0.1:8000/api/frame` 取画面。
