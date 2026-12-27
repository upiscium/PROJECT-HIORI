"""The simple rule of the trial: words and the overlap with the memories only, no model.  Made from the 60 practice scenes and nothing else."""

from __future__ import annotations

from collections.abc import Sequence
import re

from hiori.cognition.response_mode import ResponseMode

RECALL = re.compile(r"っけ|だったかな|話したよね|言ったよね|覚えてる")
POINTING = re.compile(r"あれ|あの|それ|その|例の|いつもの|招待の|予約の|お土産の|迎えが")
DECIDE = re.compile(r"どっち|べき|決めて")
PENDING = re.compile(r"分かると|決まると|見てから|聞けると|出ると|出て、|あると本人|と言っている|話し終えた|比べ終えた")
STOCK = re.compile(r"と話した|と話していた|が好き|した$|する$|だった$")
NUMBER = re.compile(r"\d")
NAMED = re.compile(r"「|」|は、|の話が|の論文が|駅|館|店|工場|並木")
WORD = re.compile(r"[一-龥々]{1,}|[ァ-ヴー]{2,}|[A-Za-z]{2,}")


def words(text: str) -> set[str]:
    return {w for w in WORD.findall(text) if w not in ("前", "昨日", "話", "何", "次", "今", "私", "人")}


def related(text: str, memories: Sequence[str]) -> list[str]:
    asked = words(text)
    return [m for m in memories if any(a in m or b in text for a in asked for b in words(m) if len(b) > 1 or a == b) or asked & words(m)]


def alike(memories: Sequence[str]) -> bool:
    """Two memories that share three letters or more, beyond stock endings: two things the user may mean."""

    bare = [STOCK.sub("", m) for m in memories]
    return any(any(a[n: n + 3] in b for n in range(len(a) - 2)) for i, a in enumerate(bare) for b in bare[i + 1:])


def choose(utterance: str, told: str, memories: Sequence[str]) -> ResponseMode:
    """``told``: what was said before, as one text."""

    if DECIDE.search(utterance) and PENDING.search(told):
        return ResponseMode.LEAVE_OPEN
    if RECALL.search(utterance) and not POINTING.search(utterance):
        found = related(utterance, memories)
        wanted = NUMBER if re.search(r"何時|いつ|何本|何個|何[A-Z]|いくつ|いくら", utterance) else NAMED
        if any(wanted.search(m) for m in found) or any(wanted.search(line) for line in told.splitlines() if related(utterance, [line])):
            return ResponseMode.ANSWER
        return ResponseMode.NOT_REMEMBERED
    if alike(memories) and not DECIDE.search(utterance):
        return ResponseMode.ASK_BACK
    return ResponseMode.ANSWER
