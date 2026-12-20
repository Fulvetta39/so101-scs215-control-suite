"""Adding up the fingers of both hands.

The models read the two hands well but kept leaving out the total
("你左手比了 4，右手比了 2。"), so the program makes sure it is there and right.
"""

from __future__ import annotations

import re

_SUM = re.compile(r"加起来|加起來|相加|加在一起|加一起|加一加|总和|總和|之和|求和|合计|合計|一共|总共|總共")
_NUMBER = r"(\d+|十[一二三四五六七八九]?|[零一二两兩三四五六七八九])"
_DIGITS = {c: n for n, c in enumerate("零一二三四五六七八九")} | {"两": 2, "兩": 2}
_VERB = r"(?:手)?(?:也|都|各)?(?:比的数字|比出|比划|比|伸出|伸|竖起|竖|举)?(?:的)?(?:了|着)?(?:是|为)?(?:数字)?\s*"
_HAND = re.compile(r"(?:左手|右手|一只手|第二只手|另一只|另一边)" + _VERB + _NUMBER)
_BOTH = re.compile(r"(?:两|兩|双)(?:只|隻)?手" + _VERB + _NUMBER)
_TOTAL = re.compile(r"((?:加起来|相加|加在一起)(?:一共|总共)?(?:就)?(?:是|等于|为|得)?\s*)" + _NUMBER)


def asks_sum(text: str) -> bool:
    return bool(_SUM.search(text))


def _value(word: str) -> int:
    if word.isdigit():
        return int(word)
    return 10 + _DIGITS.get(word[1:], 0) if word[0] == "十" else _DIGITS[word]


def keep_sum(text: str, task: str) -> str:
    """The router shortens questions; the part about adding must survive."""
    return f"{task}，加起来是多少" if asks_sum(text) and not asks_sum(task) else task


def with_sum(task: str, answer: str) -> str:
    """Add or correct the total when the answer names a number for each of two hands."""
    if not asks_sum(task):
        return answer
    hands = [_value(n) for n in _HAND.findall(answer)]
    if not hands:
        hands = [_value(n) for n in _BOTH.findall(answer)] * 2
    if len(hands) != 2:
        return answer
    total = sum(hands)
    if _TOTAL.search(answer):
        return _TOTAL.sub(lambda m: m[0] if _value(m[2]) == total else f"{m[1]}{total}", answer)
    if asks_sum(answer):
        return answer
    return f"{answer.rstrip('。.！! ')}，加起来是 {total}。"
