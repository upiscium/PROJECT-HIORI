"""Readable text for the JSON rows of the model INPUT copy (``prompt_composition.quoted_text: plain_json``).

The Attention renderer writes one canonical ASCII JSON object per line, so ``夕食`` reaches the model as
``\\u5915\\u98df``.  ASCII is what the byte counts and digests of the payload are defined on; it is not what keeps
quoted text inside its row.  That is the JSON quoting: ``"``, ``\\`` and every line break stay escaped here too.

Owns: the spelling of the characters inside the rows of the ``attention`` section that is sent to the model.
May: rewrite a COPY of that section's text.
Must not: touch the Attention payload, its byte witness or digests, or anything stored; change, drop, add or
reorder rows; change a decoded value; touch headings, the authority intro or other sections; log row text.

Fails closed: unless every line is a known heading or a canonical row, the text is returned unchanged.
"""

from __future__ import annotations

from dataclasses import replace
import json
import re
from typing import Final
import unicodedata

from hiori.attention.common import canonical_json
from hiori.attention.policy import ATTENTION_PROMPT_AUTHORITY_INTRO, ATTENTION_PROMPT_SECTION_HEADERS
from hiori.persona.evidence_limit import ATTENTION_SECTION_NAME
from hiori.persona.prompt_builder import PromptSections

_HEADINGS: Final[list[str]] = [heading.rstrip("\n") for _, heading in ATTENTION_PROMPT_SECTION_HEADERS]
_NOT_PRINTABLE_ASCII: Final[re.Pattern[str]] = re.compile(r"[^ -~]")
_IDEOGRAPHIC_SPACE: Final[str] = "　"
_STRUCTURE: Final[frozenset[str]] = frozenset('"\\{}')


def _is_readable(char: str) -> bool:
    """Letters, marks, numbers, punctuation and symbols, except look-alikes of the JSON structure characters.

    Controls, line and paragraph separators, invisible and direction-changing characters, surrogates, private-use
    and unassigned characters, and unusual spaces are not readable.
    """

    if char == _IDEOGRAPHIC_SPACE:
        return True
    return unicodedata.category(char)[0] in "LMNPS" and _STRUCTURE.isdisjoint(unicodedata.normalize("NFKC", char))


def _spell(match: re.Match[str]) -> str:
    char = match.group()
    return char if _is_readable(char) else json.dumps(char)[1:-1]


def readable_row(line: str) -> str | None:
    """One canonical row with readable characters written as themselves; None if it is not a canonical row."""

    try:
        row = json.loads(line)
        if type(row) is not dict or canonical_json(row).decode("ascii") != line:
            return None
    except (ValueError, RecursionError):
        return None
    text = json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return _NOT_PRINTABLE_ASCII.sub(_spell, text)


def readable_attention_text(text: str) -> str | None:
    """The rendered Attention text with readable rows; None if its structure is not the expected one."""

    if not text.startswith(ATTENTION_PROMPT_AUTHORITY_INTRO) or not text.endswith("\n"):
        return None
    lines = text[len(ATTENTION_PROMPT_AUTHORITY_INTRO):-1].split("\n")
    if [line for line in lines if not line.startswith("{")] != _HEADINGS:
        return None
    result = []
    for line in lines:
        readable = readable_row(line) if line.startswith("{") else line
        if readable is None:
            return None
        result.append(readable)
    return ATTENTION_PROMPT_AUTHORITY_INTRO + "\n".join(result) + "\n"


def readable_sections(sections: PromptSections) -> PromptSections | None:
    """``sections`` with readable rows in the one ``attention`` section; None if that is not possible."""

    attention = [index for index, item in enumerate(sections.sections) if item.name == ATTENTION_SECTION_NAME]
    if len(attention) != 1:
        return None
    index = attention[0]
    old = sections.sections[index]
    text = readable_attention_text(old.text)
    if text is None:
        return None
    return replace(
        sections, sections=(*sections.sections[:index], replace(old, text=text), *sections.sections[index + 1:])
    )
