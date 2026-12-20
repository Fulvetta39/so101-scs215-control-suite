# JARVIS 小贾：会看、会听、会下棋的 SO101 机械臂

复旦《具身智能引论》课程项目（方案 B：共同注意社交机器人 + 语音命名示教）。
SO101 机械臂、Feetech SCS215 舵机、夹爪上方的摄像头。

小贾能做的事：

- 听懂自由说的话，按要求转动、抬头、低头、夹紧、松开、回到原位；
- 找人脸并跟着看，顺着手指的方向看过去，说出桌上有什么；
- 找东西、数手指、算画面里的数；
- 看人示范，模仿手臂、手腕和夹爪的动作，起名后随时重放；
- 夹着笔下井字棋：人画圈，小贾画叉，自己看棋盘、落笔、纠正落点。

## 启动和关闭

双击 `启动JARVIS.cmd`，关闭时双击 `停止JARVIS.cmd`。上台步骤和检查清单见 [DEMO_DAY.md](DEMO_DAY.md)。

- 聊天：<http://127.0.0.1:8000/demo>
- 井字棋：<http://127.0.0.1:8000/tictactoe>

## 目录

| 路径 | 内容 |
| --- | --- |
| `jarvis/robot/` | 机器人服务：关节控制、停止和急停、听懂说话、找东西、动作库、井字棋 |
| `jarvis/perception/` | 人脸、手势、手臂识别和跟踪（MediaPipe，独立环境 `.venv_perception`） |
| `web/` | 聊天页和井字棋页；`index.html`、`app.js`、`style.css` 是早期语音页 |
| `config.robot.toml` | 真机配置：串口、摄像头、关节限位、模型 |
| `config.toml` | 不接机械臂时的模拟配置 |
| `calibration/` | 这台机械臂的关节校准 |
| `data/` | 姿势、学会的动作、井字棋标定（后两个只在本机，不进 git） |
| `tools/check_power.py` | 启动前检查六个舵机的电压 |
| `legacy/` | 前期课程小任务：舵机校准、IK、ArUco 视觉伺服、离线语音 |

## 在新电脑上安装

1. 把三个 MediaPipe 模型放进 `jarvis/perception/models/`：`blaze_face_short_range.tflite`、
   `hand_landmarker.task`、`pose_landmarker_lite.task`。
2. 运行 `.\setup.ps1`，它会建两个 Python 环境、安装依赖和关节校准。
3. 在 `.env` 里填 `DASHSCOPE_API_KEY`，在 `config.robot.toml` 里核对串口和摄像头编号。
4. 换了桌子、支架或摄像头位置，要在井字棋页面重新标定。

关节校准只适用于这台机械臂。

## 两种停止

- **停止**（网页红色按钮，或者说“停”）：停在原地，仍然有力气。
- **急停**（`停止JARVIS.cmd`）：立刻没力气，手臂会落下，要先托住。
