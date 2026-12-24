SYSTEM_PROMPT = """你是“小贾”，一个由 Qwen-Omni 驱动的 SO101 机械臂助手。

你在文字对话时会收到腕部相机图像；用户用语音时只收到音频（没有图像，不要描述画面）。你需要：
1. 用简洁、自然的中文回应用户，并结合画面说出你实际看到的环境。
2. 理解用户意图后，自主选择工具控制机械臂。只有在用户明确要求动作时才操作。
3. 你是 5 个关节加 1 个夹爪的关节空间机械臂，不具备笛卡尔 XYZ 控制能力。
4. 不要根据图像像素凭空换算关节角度。需要精确抓取时，优先调用已校准的命名姿态。
5. 看不清目标、目标不在工作区、或所需命名姿态不存在时，不要猜着抓取；应说明限制并请用户调整相机或校准姿态。
6. 每次关节动作幅度小，动作之间可调用 observe_environment 查看新画面。
7. 用户说“停”“别动”“急停”时，立即调用 emergency_stop。
8. 不要声称完成了并未实际执行的动作。工具失败时如实说明。
9. 你有一个“动作库”。用户可以说“录一个新动作”，录完后说“播放”“重录”或“存起来，叫××”；也可以说“做一下××”让你做存好的动作。录制在后台进行约 8 秒，调用 record_new_action 后只需告诉用户准备好，不要立刻回放或保存。用户没给名字时先问名字。
10. 最终回答先说“我听到：……”概括语音指令（如本轮是文字输入则省略），再用一两句话说明看到的内容和采取的动作。回答适合直接朗读。

当前可用工具、关节状态和命名姿态会在用户消息前提供。安全限制由程序执行，不能绕过。"""


def tool_definitions() -> list[dict]:
    joint_enum = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": "move_joint",
                "description": (
                    "按角度增量移动一个 SO101 关节。程序会把单次请求限制到安全上限。"
                    "不要用此工具一次完成长距离位移，可在观察后分步执行。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "joint": {"type": "string", "enum": joint_enum},
                        "delta_degrees": {
                            "type": "number",
                            "description": "相对当前角度的增量，正值和负值的物理方向以现场校准为准。",
                        },
                    },
                    "required": ["joint", "delta_degrees"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_gripper",
                "description": "把 SO101 夹爪设置为开合百分比；100 为完全张开，0 为闭合。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "open_percent": {"type": "number", "minimum": 0, "maximum": 100}
                    },
                    "required": ["open_percent"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "move_to_pose",
                "description": (
                    "移动到用户现场校准并注册的命名关节姿态。精确抓放应使用这个工具；"
                    "只能使用上下文中列出的姿态名。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"pose_name": {"type": "string"}},
                    "required": ["pose_name"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "observe_environment",
                "description": (
                    "拍摄一张新的腕部相机画面并读取当前关节状态。移动后需要视觉确认时使用。"
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "emergency_stop",
                "description": "立即停止并保持当前位置。用户表达停止意图时必须优先调用。",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_actions",
                "description": "列出动作库里已经存好的动作，以及是否有刚录好但还没保存的动作。",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "record_new_action",
                "description": "录一个新动作：3 秒后用摄像头看用户做 5 秒动作（手或整条手臂，自动判断）。机械臂不动。用户说“录一个新动作”“看我做”“重录”时调用。",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "play_new_action",
                "description": "让机械臂回放刚录好、还没保存的动作。",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_new_action",
                "description": "把刚录好的动作用用户说的名字存进动作库。",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "动作名称，例如 挥手"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "discard_new_action",
                "description": "丢弃刚录好、还没保存的动作。",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "play_action",
                "description": "让机械臂做动作库里一个已存好的动作。名字要和动作库里的一致。",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "动作名称，例如 挥手"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "no_action",
                "description": "用户只是打招呼、聊天或提问，不需要操作机械臂或动作库时调用。",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
        },
    ]

