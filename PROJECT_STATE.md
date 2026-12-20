# 当前项目状态

**更新时间：** 2026-12-07（迁入 GitHub 仓库）  
**项目：** JARVIS 方案 B，共同注意社交机器人 + 语音命名示教

**当前精简范围：** 只保留人脸跟踪、手指指向、机械臂平滑伺服和急停恢复。语音 Agent
与物体命名默认关闭，仅作为后续可选的旧功能保留。

## 2026-12-07 真机恢复（Noct 笔记本）

- COM5（CH343），6 个 SCS215 型号正确，EEPROM 限位与 `calibration/so101-follower.json`
  一致；腕部相机为索引 1，实际输出 800×480；供电约 4.7–5.0 V（扭矩偏小）。
- `.venv` / `.venv_perception` 已重建；`pyproject.toml` 的 robot 依赖改为
  `lerobot[feetech]`（原来缺 `feetech-servo-sdk`，服务无法连接）。
- 新增 `[camera] rotate`（0/180），在采集源处旋转画面；方向问题一律用它解决，
  不要改 `--vertical-sign`。当前腕部滚转转到 +100 端后画面已正，`rotate = 0`。
- 新工作姿态 `face_home`（抬起、相机约在人脸高度）已存入 `data/poses.robot.json`；
  该姿态下肩关节靠在下限位，关扭矩时实测不会倒，但仍需手扶。
- 指向诊断工具 `tools/pointing_diagnostics.py`（只输出聚合计数）。60 s 实测：
  食指长度阈值 0.80 拒掉 68% 的有手帧；放宽到 0.60 后，有手帧判为指向从 32% 升到 81%。
- 修复：舵机 SDK 的串口 `is_using` 标志卡住后所有指令报 “Port is in use”；
  `jarvis/robot/robot.py` 的 `with_port_recovery` 清标志并重试一次。
- 真机复测（`face_home` 姿态，Smooth 模式）：人脸跟随与指向转向方向正确，Noct 确认“没什么问题”。
- 测试：44 项通过。

**当前精简范围：** 只保留人脸跟踪、手指指向、机械臂平滑伺服和急停恢复。语音 Agent
与物体命名默认关闭，仅作为后续可选的旧功能保留。


## 已完成

- 人脸检测、主目标选择、左右/上下跟随；
- 人脸关键点校验、两帧确认和短时丢失保持；
- 人脸离开画面后的有限范围搜索与反向回扫；
- MediaPipe Hands 双手关键点、食指指向和二维指向射线；
- 指向优先于人脸跟随；
- SO101 水平 `shoulder_pan` 和垂直 `wrist_flex` 控制；
- 30 Hz 连续目标伺服、速度限制、加速度限制和目标超前限制；
- 网页实时画面、注意状态、急停和安全恢复；
- SCS215 校准、关节限位、命名姿态和自动测试。

## 已验证

- 左右、上下和四方向指向符号正确；
- 水平 `3°`、垂直有效脉冲和连续伺服均做过真机测试；
- 统一页面 `http://127.0.0.1:8000/demo` 已验证；
- 急停后不关闭服务即可安全恢复力矩；
- 自动测试最近一次为 35 项通过；
- 验证记录位于 `data/visual_perception_validation.json`。

## 当前模式

- `run_midterm_demo.ps1`：平衡模式；
- `run_midterm_demo.ps1 -HighSensitivity`：高灵敏；
- `run_midterm_demo.ps1 -Smooth`：30 Hz 连续伺服。

## 2026-11-27 迁入仓库后的改动

- `so101_agent/` 改名为 `jarvis/robot/`；旧课程模块移到 `legacy/`；
- 停止分成两种：`/api/stop` 停止并保持（不卸力），`/api/estop` 急停卸力；
- 关节角度按每个关节的校准范围换算成真实角度（`degree_conversion = "calibration"`）。
  之前固定按 0.667 单位/度换算，shoulder_pan 命令 3° 实际只转约 2.1°；
- 平滑伺服增加跟随误差看门狗：命令与实测偏差超过 10° 持续 1 秒即停止并保持；
- 以上改动只在 mock 上测试过，尚未上真机验证。

## 2026-12-20 更新

- 摄像头改装在夹爪上方：`[camera] rotate = 180`，`wrist_roll` 约 -81 时画面正立；模仿动作不再转夹爪。
- 夹爪可用语音“夹紧/松开”，做动作时保持夹持。
- “帮我找东西”（`jarvis/robot/find.py`）：扫视、对准、回报。待真机验证。
- 井字棋（`jarvis/robot/tictactoe.py`，页面 `/tictactoe`）：手扶标定四角，机械臂画叉、人画圈。待真机标定和试画。
- 语音按厘米平移夹爪（`jarvis/robot/reach.py`，`move_gripper`）、按编号转舵机（`turn_servo`，1～6 号）。模拟测试通过，待真机确认。

## 已知限制

- 当前没有完成可靠的相机内参、手眼变换、桌面三维交点和 IK；
- 当前默认不启用语音对话和物体命名；
- 没有正式的 10 次指向成功率统计；
- 连续技能示教尚未完成，目前只有静态命名姿态；
- 手部识别仍受光照、遮挡和手掌朝向影响；
- 电源存在限制，多关节长时间运动前必须检查现场供电。

## 硬件

- SO101 + Feetech SCS215；
- 控制板连接串口和相机索引以当前电脑检测结果为准；
- 同一机械臂的校准文件位于 Hugging Face LeRobot 校准目录；
- 交接包中的校准只适用于同一套未拆装的机械臂。

## 关键文件

- `jarvis/perception/`：人脸、手部、指向、连续伺服和物体命名；
- `jarvis/robot/`（原 `so101_agent/`）：机器人服务、安全控制和 Qwen Agent；
- `web/demo.html`：当前统一人脸/手指页面；
- `web/index.html`：旧语音页面，默认停用；
- `run_midterm_demo.ps1`：视觉共同注意演示；
- `handoff_doctor.py`：串口、相机、模型和校准检查；
- `data/`：姿态和聚合验证结果。
