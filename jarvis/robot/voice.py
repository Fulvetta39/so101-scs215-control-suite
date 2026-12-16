"""Speech-to-text and short chat replies for the demo chat (DashScope).

Both are single, small requests: Qwen3-ASR for audio, and a fast text model
for anything that is not a fixed command (see commands.py).
"""

from __future__ import annotations

import base64
import os
from collections import deque
from typing import Any

from openai import OpenAI

from .config import LLMSettings

CHAT_PROMPT = (
    "你是“小臂”，一台会看人、会跟着手指看、能看示范学动作的 SO101 机械臂。"
    "用一两句自然的中文口语回答，适合直接朗读，不要列表，不要表情。"
    "你能做的：录一个新动作（用户说“录一个新动作”），存起来并命名（“存起来，叫××”），"
    "按名字做动作库里的动作（“做一下××”），以及“停”。"
    "你不能抓取物体，也不能做动作库以外的动作；被要求时如实说明，并告诉对方怎么教你。"
)


class VoiceError(RuntimeError):
    pass


class VoiceService:
    def __init__(self, settings: LLMSettings, client: Any | None = None):
        self.settings = settings
        self.client = client or self._make_client()
        self.history: deque[dict[str, str]] = deque(maxlen=6)

    def _make_client(self) -> OpenAI:
        key = os.getenv(self.settings.api_key_env, "").strip()
        if not key or key == "sk-your-api-key":
            raise VoiceError(f"未设置 {self.settings.api_key_env}，请在 .env 里填入 API Key。")
        return OpenAI(api_key=key, base_url=self.settings.base_url, timeout=30)

    def transcribe(self, wav: bytes) -> str:
        audio = base64.b64encode(wav).decode("ascii")
        try:
            response = self.client.chat.completions.create(
                model=self.settings.asr_model,
                messages=[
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
        return (response.choices[0].message.content or "").strip()

    def chat(self, text: str, library: list[str]) -> str:
        context = "动作库：" + ("、".join(library) if library else "空")
        messages = [{"role": "system", "content": CHAT_PROMPT + "\n" + context}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": text})
        try:
            response = self.client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0.5,
                max_tokens=120,
                extra_body={"enable_thinking": False},
            )
        except Exception as exc:
            raise VoiceError(f"对话模型调用失败：{exc}") from exc
        reply = (response.choices[0].message.content or "").strip() or "我没听明白，可以再说一次吗？"
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": reply})
        return reply
