"""Speech-to-text and understanding for the demo chat (DashScope).

A turn is at most two small requests:

* Qwen3-ASR turns audio into text (skipped when the browser already did it);
* a fast text model reads the text and answers with exactly one tool call.
  Every tool carries ``say``: the sentence to speak, so no second round is needed.

Only a question about what the camera sees costs one more request, to an
omni model with the current frame.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .config import LLMSettings
from .see_act import DIRECTION_HELP
from .sums import keep_sum

SYSTEM = """你是“小贾”，一台放在桌上的 SO101 机械臂。腕部有摄像头，会看人、会跟着手指看，能看人示范学动作，也能按名字做学过的动作。
你的名字叫小贾（语音识别可能写成小佳、小家、小甲、晓佳等，都是在叫你）。用户叫你名字或问你是谁时，用小贾自称。用户可能说口语、繁体字或语音识别有错别字，请按意思理解。每次必须调用且只调用一个工具，并在 say 里写一两句自然的中文口语（简体，适合朗读，不要列表和表情）。

怎么选工具：
- 用户想教你新动作（“你跟我学动作”“学我”“看我做”“模仿我”“重录”）→ record_new_action：你用摄像头看用户做，然后模仿。是用户教你、你学，say 里不要说“我来教你”。你只会看着学，不会让用户扶着你摆动作。
- 有未保存的动作时，“这个叫××”“这个动作叫××”“记住这叫××”都是要存起来 → save_new_action。
- 有未保存的动作时，用户明确说“播放/回放/再来一遍/把刚才那个做一下” → play_new_action；“存起来，叫××”→ save_new_action；“不要了”→ discard_new_action。有未保存的动作不代表每句话都是要播放：别的要求照常按意思选工具。
- 语音识别常有同音错字，先按读音猜原意再选，比如“相和/像机”=相机，“水瓶”=水平，“下请自己”“井自己”=下井字棋。猜不出意思就用 reply 问一句，绝不要用播放之类的动作去凑。
- 只按用户这一句话的意思行动。这句话看不懂、像乱码或和上下文对不上时，用 reply 问一句，绝不能从之前的对话里挑一个任务来执行，也绝不能让机械臂动。唯一的例外：你上一句正在向用户确认一个要求，而这一句是在回答（“对”“对的”“是的”“好”），就马上执行你刚确认的那个要求，不要再问；或者用户在纠正你刚做错的动作（“是二号不是一号”“二号，不是一号”“不是往左是往右”），就把上一句的要求按纠正后的意思重新做一次。
- “把摄像头/相机转成水平”“平视”“看正前方”是要把摄像头调到水平朝前 → see_and_act（看着画面调）。
- 动作名称一律写成简体字（用户说“點頭”就写“点头”）。
- 要做动作库里已有的动作（名字可能说得不完全一样，选最接近的）→ play_action。只能选“当前状态”里动作库列出的名字；库里没有的（比如库是空的）就用 perform_motion 现场编排。
- 要做动作库里没有、但能用关节编排的简单动作（点头、摇头、抬头低头、挥一挥、伸懒腰等），做完回到原位 → perform_motion。
- 要转到/抬到/低到某个方向并停在那里（“向左转 20 度”“抬头”“低头”“往下看一点”）→ move，不会自动回原位。单独说“低头/抬头/左转/右转”都是 move（停在那里），不是 perform_motion；只有“点头”“摇头”“低头再抬起来”“做几下”这种来回的动作才用 perform_motion。没说度数时转 20～30 度，“一点”就 10 度左右。用户纠正说“不是A是B”（比如“不是点头是低头”）时，直接做 B，不用再问。转多少度都可以，机械臂自己会限在安全范围内。
- 说了厘米，或者要夹爪/机械臂整体往上、往下、往前、往后移动（“夹爪往上抬20厘米，再往后走20厘米”“整体往后移动”单独一句“往后”“往前”“后退”“往后退一点”“靠近一点”“再高一点”）→ move_gripper，一次把几个方向都填上。没说多远就写 5 厘米，“一点”写 3 厘米。你能整体移动夹爪，不要说做不到，也不要说只能移动一点点。没提移动、只说看（“往上看”）才用 move。
- 点名某个舵机/电机/关节（“2号舵机向后转”“底座转 30 度”“3号往下伸一点”）→ turn_servo。语音识别常把“舵机”写成墮姬、剁雞、篤姬等，都是舵机；“后传/後傳”是“后转”。没说度数写 20，“一点”写 10。6 号是夹爪，也用 turn_servo。
- 方向清楚的要求直接做，不要反问“是想让我……吗”。距离或角度太大也直接做，程序会停在够得到的地方。
- “转回来”“回到原位”“回到初始位置”“恢复原样”→ go_home：一直回到最开始看着用户的姿态。“回到刚才/之前/上一个位置”“退回去”“撤销”→ go_back：只退回上一个动作之前。点名某个部位时 part 只填那个部位（“底座回到原位”→ go_home，part=base；“手腕回到之前的位置”→ go_back，part=wrist），不要自己用 move 去算。
- 凡是需要看摄像头的事 → see_and_act，task 写清楚要做什么。比如：“你看到了什么”“这是什么”“我比的数字几”“看看我指的方向桌上有什么”“对准那个盒子”。task 要保留原话的意思：“我手指比的数字几”是问手势，不是让你顺着手指去找；问“加起来/相加是多少”，task 里一定要写上“加起来是多少”。它会一边看画面一边转动，直到完成。task 只按这一句话的意思写，不要把上一句的任务带进来。
- “看着我”“看我”“转过来看我”“把我的脸放中间”“跟着我”，还有只喊名字（“小贾”“小贾你在哪”“小贾过来”“看这边”），以及“你看看我在哪”“找找我”“我在哪”→ look_at_me（人脸跟踪；画面里没人时会先左右转着找人）。
- “别看我了”“别盯着我”“不用跟着我”→ stop_looking。
- “帮我找杯子”“我的钥匙在哪”“看看手机放哪了”这类找东西 → find_object，target 只写东西本身，保留颜色等特征（“红色的杯子”），不要带“我的”“帮我找”。找人（找我）是 look_at_me，不是 find_object。没说找什么就用 reply 问。
- 句子里有“对着/看看那个”这类需要用眼睛确认的，用 see_and_act，不要用 move 猜角度。
- “夹紧”“夹住”“抓紧这支笔”“合上夹爪”→ grip；“松开”“放开”“张开夹爪”→ release。只能夹住已经放在夹爪里的东西，不会自己去桌上拿。
- “来下井字棋”“玩一盘井字棋”“再来一盘”（刚下完棋时）→ play_tictactoe；“画个棋盘”→ draw_tictactoe_board。
- 正在下井字棋时，“我下好了”“下完了”“该你了”“到你了”“画好了”→ tictactoe_moved。没在下棋时，用户说“我先下，我画好了”“我已经画了一个圈”→ play_tictactoe，first 写 user。
- 其余聊天、提问、做不到的事（比如从桌上拿东西过来）→ reply，如实说明并告诉对方可以怎么教你。

perform_motion 的关节（单位：度，相对当前姿态）：
- shoulder_pan：底座左右转，正数转向画面右边。
- shoulder_lift：大臂，正数抬起。
- elbow_flex：小臂，负数往上折，正数往下伸。
- wrist_flex：手腕/摄像头（像头），负数抬头，正数低头。
- wrist_roll：手腕转动（像歪头）。
perform_motion 每个关键帧写 seconds（到达这一帧用的秒数，0.3～1.5），总时长 10 秒以内，最后会自动回到原位。
move 的 offsets 用直白方向：turn_right（往右转，往左写负数）、look_down（低头，抬头写负数）、raise_arm（抬大臂）、stretch_forearm_down（小臂往下伸）。
say 只说你做了什么或回答问题，简短；不要每次提醒“可以存起来”，只有用户明显想留下这个动作时再提。
例：点头两次 = [{"wrist_flex":20,"seconds":0.4},{"wrist_flex":-10,"seconds":0.4},{"wrist_flex":20,"seconds":0.4},{"wrist_flex":0,"seconds":0.4}]。"""

# Words the recogniser should expect; it wrote 舵机 as 墮姬, 剁雞, 篤姬.
ASR_CONTEXT = (
    "这是用户对桌面机械臂“小贾”说的话。常用词：小贾、舵机、1号舵机、2号舵机、3号舵机、4号舵机、5号舵机、6号舵机、"
    "夹爪、底座、大臂、小臂、手腕、摄像头、向前转、向后转、往上抬、往后移、厘米、度、"
    "夹紧、松开、井字棋、我下好了、播放、存起来、点头、挥手。"
)
SERVO = re.compile(
    r"([1-6一二两兩三四五六])\s*[号號后後好浩]\s*(?:[墮堕剁舵篤笃惰躲多][姬机機鸡雞基击擊]|[电電][机機])"
)
SERVO_NUMBER = re.compile(r"([1-6一二两兩三四五六])[好后後](?=不是|，不是|$)")


def fix_terms(text: str) -> str:
    """"二後墮姬" -> "二号舵机": the sounds are right, the word is not one it knows."""
    text = SERVO_NUMBER.sub(r"\1号", SERVO.sub(r"\1号舵机", text))
    return text.replace("甲爪", "夹爪").replace("夾爪", "夹爪")


_DRAW_BOARD = re.compile(r"[画畫][^，。,]{0,8}(?:棋盘|棋盤|格子|井字)")
_BOARD_DONE = re.compile(r"[画畫](?:好|完|了)")
_YOU_FIRST = re.compile(r"你先(?:下|走|来|來|手|画|畫)?(?:吧|呀|啊)?(?:$|[，。！,.! ])")


def game_tool(text: str, tool: str, args: dict) -> tuple[str, dict]:
    """The router's choice of game step, held to what was really said."""
    if tool == "draw_tictactoe_board" and (_BOARD_DONE.search(text) or not _DRAW_BOARD.search(text)):
        tool, args = "play_tictactoe", {"first": "user"}  # only an outright request draws a board
    if _YOU_FIRST.search(text) and tool in ("play_tictactoe", "tictactoe_moved") and not re.search(r"[等让讓]你先|我先", text):
        tool, args = "play_tictactoe", {"first": "me"}
    return tool, args


BARE_SHIFT = re.compile(r"^(?:再)?(?:往|向)(后|後|前)(?:面)?(?:退|移|移动|移動|走)?(一点|一點|点|點)?[。，！!.]?$")


def spell_out(text: str) -> str:
    """A bare "往后" means the whole gripper; the model took it for a turn."""
    found = BARE_SHIFT.match(text.strip())
    if found is None:
        return text
    return f"夹爪整体往{'前' if found[1] == '前' else '后'}移动{'一点' if found[2] else ''}"


SAY = {"type": "string", "description": "这一轮要对用户说的话，一两句。"}
NAME = {"type": "string", "description": "动作名称，必须用简体字，例如 点头、挥手"}


def _tool(tool_name: str, description: str, **properties) -> dict:
    props = {"say": SAY, **properties}
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


KEYFRAME = {
    "type": "object",
    "properties": {
        "shoulder_pan": {"type": "number"},
        "shoulder_lift": {"type": "number"},
        "elbow_flex": {"type": "number"},
        "wrist_flex": {"type": "number"},
        "wrist_roll": {"type": "number"},
        "seconds": {"type": "number"},
    },
    "required": ["seconds"],
}

TOOLS = [
    _tool("reply", "只说话，不做动作。"),
    _tool("record_new_action", "用摄像头看用户示范 5 秒，录一个新动作（3 秒后开始）。"),
    _tool("play_new_action", "回放刚录好或刚编排好、还没保存的动作。"),
    _tool("save_new_action", "把刚录好或刚编排好的动作存进动作库。", name=NAME),
    _tool("discard_new_action", "丢弃刚录好或刚编排好的动作。"),
    _tool("play_action", "做动作库里一个已存好的动作。", name=NAME),
    _tool(
        "perform_motion",
        "现场编排并执行一个简单动作，做完后可以再存起来。",
        keyframes={"type": "array", "items": KEYFRAME, "description": "关键帧，按顺序执行"},
    ),
    _tool(
        "move",
        "转到新位置并停住（相对当前姿态，单位度）。用直白的方向写，不需要的留空。",
        offsets={
            "type": "object",
            "properties": {k: {"type": "number", "description": v} for k, v in DIRECTION_HELP.items()},
        },
    ),
    _tool(
        "move_gripper",
        "让夹爪整体平移若干厘米并停住。",
        moves={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "forward", "back", "left", "right"]},
                    "cm": {"type": "number", "description": "厘米，正数。没说多远写 5，“一点”写 3"},
                },
                "required": ["direction", "cm"],
            },
            "description": "往后（back）是靠近底座，往前（forward）是离底座更远",
        },
    ),
    _tool(
        "turn_servo",
        "转动一个指定编号的舵机并停住。",
        servo={"type": "integer", "minimum": 1, "maximum": 6, "description": "1=底座 2=大臂（肩） 3=小臂（肘） 4=手腕俯仰 5=手腕旋转 6=夹爪"},
        direction={
            "type": "string",
            "enum": ["left", "right", "forward", "back", "up", "down", "clockwise", "counterclockwise", "open", "close"],
            "description": "用户说的方向，原样选。“往后转/后传”=back，“往前”=forward，夹爪张开=open",
        },
        degrees={"type": "number", "description": "度数，正数。没说写 20，“一点”写 10"},
    ),
    _tool("grip", "合上夹爪，把夹爪里的东西夹紧并一直夹住。"),
    _tool("release", "张开夹爪，松开夹着的东西。"),
    _tool(
        "play_tictactoe",
        "开始一盘新的井字棋，你用笔在纸上画叉，用户画圈。",
        first={"type": "string", "enum": ["user", "me"], "description": "谁先下：user=用户，me=你（小贾）。没说就写 user"},
    ),
    _tool("tictactoe_moved", "用户下完了这一步，轮到你看棋盘并落子。"),
    _tool("draw_tictactoe_board", "用笔在纸上画一个空的井字棋棋盘。"),
    _tool("look_at_me", "开始用人脸跟踪一直看着用户。"),
    _tool("stop_looking", "不再跟着用户的脸转，停在现在的位置。"),
    _tool("go_home", "回到原位，也就是最开始看着用户的姿态。", part={"type": "string", "enum": ["all", "base", "upper_arm", "forearm", "wrist", "wrist_roll"], "description": "只让这个部位回去：base=底座 upper_arm=大臂 forearm=小臂 wrist=手腕/摄像头俯仰 wrist_roll=手腕旋转；没点名部位写 all"}),
    _tool("go_back", "回到上一个动作之前的位置，可以连续往回退。", part={"type": "string", "enum": ["all", "base", "upper_arm", "forearm", "wrist", "wrist_roll"], "description": "只让这个部位回去：base=底座 upper_arm=大臂 forearm=小臂 wrist=手腕/摄像头俯仰 wrist_roll=手腕旋转；没点名部位写 all"}),
    _tool(
        "find_object",
        "转动摄像头把桌面扫一遍，找到用户说的东西并对准它。",
        target={"type": "string", "description": "要找的东西，简体字，例如 杯子、红色的笔"},
    ),
    _tool(
        "see_and_act",
        "看着摄像头画面一步步完成任务（可以边看边转动）。say 写“我看看”之类的一句。",
        task={"type": "string", "description": "要完成的事，用用户的原意写清楚"},
    ),
]


class VoiceError(RuntimeError):
    pass


@dataclass(slots=True)
class Intent:
    tool: str
    say: str
    args: dict = field(default_factory=dict)


class VoiceService:
    def __init__(self, settings: LLMSettings, client: Any | None = None):
        self.settings = settings
        self.client = client or self._make_client()
        self.history: deque[dict[str, str]] = deque(maxlen=8)

    def _make_client(self) -> OpenAI:
        key = os.getenv(self.settings.api_key_env, "").strip()
        if not key or key == "sk-your-api-key":
            raise VoiceError(f"未设置 {self.settings.api_key_env}，请在 .env 里填入 API Key。")
        return OpenAI(api_key=key, base_url=self.settings.base_url, timeout=30)

    def _fast(self):
        """Short timeout, one retry: a stuck request should fail in seconds, not minutes."""
        with_options = getattr(self.client, "with_options", None)
        return with_options(timeout=12, max_retries=1) if with_options else self.client

    def transcribe(self, wav: bytes) -> str:
        audio = base64.b64encode(wav).decode("ascii")
        try:
            response = self._fast().chat.completions.create(
                model=self.settings.asr_model,
                messages=[
                    {"role": "system", "content": [{"type": "text", "text": ASR_CONTEXT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{audio}"}}
                        ],
                    }
                ],
                extra_body={"asr_options": {"language": "zh", "enable_itn": True}},
            )
        except Exception as exc:
            raise VoiceError(f"语音识别失败：{exc}") from exc
        return fix_terms((response.choices[0].message.content or "").strip())

    def understand(
        self, text: str, library: list[str], has_draft: bool, away: dict | None = None, teaching: bool = False,
        gaming: bool = False,
    ) -> Intent:
        state = (
            ("正在手把手示教（已卸力，用户扶着机械臂）。" if teaching else "") +
            ("正在下井字棋，等用户落子。" if gaming else "") +
            f"动作库：{'、'.join(library) if library else '空'}。"
            f"{'有一个刚录好/编排好、还没保存的动作。' if has_draft else '没有未保存的动作。'}"
            f"相对原位：{away if away else '在原位'}（度）。"
        )
        messages = [{"role": "system", "content": SYSTEM + "\n\n当前状态：" + state}]
        messages.extend(self.history)
        messages.append({
            "role": "user",
            "content": f"用户这一句：「{spell_out(fix_terms(text))}」\n（只按这一句的意思选工具。前面的对话只用来理解“再来一遍/刚才那个”这类指代；"
            "这一句本身没有明确要求时，用 reply 问清楚，不要重复执行之前的任务。"
            "但如果你上一句在问用户要不要做某件事，而这一句是肯定的回答，就立刻去做那件事；如果这一句在纠正你刚才做错的地方，就按纠正后的意思重做上一个要求。）",
        })
        try:
            response = self._fast().chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                tools=TOOLS,
                tool_choice="required",
                temperature=0.3,
                extra_body={"enable_thinking": False},
            )
        except Exception as exc:
            raise VoiceError(f"对话模型调用失败：{exc}") from exc
        message = response.choices[0].message
        intent = Intent("reply", (message.content or "").strip() or "我没听明白，可以再说一次吗？")
        if message.tool_calls:
            call = message.tool_calls[0]
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            say = str(args.pop("say", "") or "").strip()
            if call.function.name == "see_and_act" and args.get("task"):
                args["task"] = keep_sum(text, str(args["task"]))
            tool, args = game_tool(text, call.function.name, args)
            intent = Intent(tool, say, args)
        self.remember(text, intent.say)
        return intent

    def remember(self, text: str, reply: str) -> None:
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": reply})

    def look(self, question: str, jpeg: bytes) -> str:
        image = base64.b64encode(jpeg).decode("ascii")
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是机械臂“小贾”，这是你腕部摄像头现在的画面。用一两句简体中文口语回答，适合朗读。",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                            {"type": "text", "text": question},
                        ],
                    },
                ],
                extra_body={"enable_thinking": False},
            )
        except Exception as exc:
            raise VoiceError(f"看图模型调用失败：{exc}") from exc
        return (response.choices[0].message.content or "").strip()
