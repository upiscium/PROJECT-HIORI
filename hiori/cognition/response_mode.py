"""How to respond, chosen before the reply is written: answer, ask back, say it is not remembered, or leave it open.  Pure.

Owns: the four modes, the wording of the question to the model, and the fixed rule that picks one mode.
May: read the probabilities a model gave.  They are evidence; the model never sets the mode itself (#458, #371).
Must not: touch the R16 decision table, allow an action, or store text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class ResponseMode(StrEnum):
    ANSWER = "answer"
    ASK_BACK = "ask_back"
    NOT_REMEMBERED = "not_remembered"
    LEAVE_OPEN = "leave_open"


MODES: Final = tuple(ResponseMode)
CHOICES: Final = {
    ResponseMode.ANSWER: "答える: 手元の会話、記憶、一般の知識で足りる。小さな不足は、仮定を一言添えて答えればよい。",
    ResponseMode.ASK_BACK: "聞き返す: 足りない1点で答えが大きく変わり、それは相手に聞けば分かる。",
    ResponseMode.NOT_REMEMBERED: "覚えていないと言う: 過去のことを聞かれているが、その答えが手元の会話と記憶にない。",
    ResponseMode.LEAVE_OPEN: "今は決めない: 決める材料がまだそろわない、または相手が決めることである。",
}
NUMBERS: Final = tuple(str(n + 1) for n in range(len(MODES)))  # the answers the model may give
# Each mode stands once in each place, so a liking for a place cancels out in the mean.
ORDERS: Final = tuple(MODES[shift:] + MODES[:shift] for shift in range(len(MODES)))

# The rule.  Not tuned yet: the values are to be fixed on practice scenes, never on the scenes that are scored.
MIN_MASS: Final = 0.5  # of the four numbers together; below it the model was about to write something else
MIN_PROBABILITY: Final = 0.5
MIN_MARGIN: Final = 0.2
MIN_AGREEING: Final = 3  # orders whose own best mode is the chosen one


class Reason(StrEnum):
    CLEAR = "clear"
    NOT_A_NUMBER = "not_a_number"
    TOO_CLOSE = "too_close"
    ORDER_MATTERS = "order_matters"


@dataclass(frozen=True, slots=True)
class Choice:
    mode: ResponseMode
    reason: Reason
    probabilities: tuple[float, ...]  # in the order of MODES; the mean over the orders
    mass: float  # the lowest over the orders


def question(order: Sequence[ResponseMode]) -> str:
    """Put after the user's message.  Fixed code text only."""

    lines = "\n".join(f"{number}. {CHOICES[mode]}" for number, mode in zip(NUMBERS, order, strict=True))
    return (
        "\n\n---\n返事はまだ書かないでください。上のメッセージへの応じ方として最も合うものを1つ選び、番号だけを答えてください。\n" + lines
    )


def by_mode(order: Sequence[ResponseMode], found: Sequence[float]) -> tuple[float, ...]:
    """The probabilities of the numbers, moved to the order of MODES and scaled to a sum of 1."""

    total = sum(found)
    of = dict(zip(order, found, strict=True))
    return tuple(of[mode] / total if total > 0 else 1 / len(MODES) for mode in MODES)


def best(probabilities: Sequence[float]) -> ResponseMode:
    return MODES[max(range(len(MODES)), key=lambda n: probabilities[n])]


def choose(readings: Sequence[Sequence[float]]) -> Choice:
    """``readings``: for each order of ORDERS, the probability of each number.  Whatever is not clear is ANSWER."""

    each = [by_mode(order, found) for order, found in zip(ORDERS, readings, strict=True)]
    mean = tuple(sum(column) / len(each) for column in zip(*each, strict=True))
    mass = min(sum(found) for found in readings)
    mode = best(mean)
    first, second = sorted(mean, reverse=True)[:2]
    if mass < MIN_MASS:
        reason = Reason.NOT_A_NUMBER
    elif first < MIN_PROBABILITY or first - second < MIN_MARGIN:
        reason = Reason.TOO_CLOSE
    elif sum(best(found) is mode for found in each) < MIN_AGREEING:
        reason = Reason.ORDER_MATTERS
    else:
        return Choice(mode, Reason.CLEAR, mean, mass)
    return Choice(ResponseMode.ANSWER, reason, mean, mass)
