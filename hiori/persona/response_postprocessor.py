"""Postprocess model responses into visible and ephemeral-private channels."""

from dataclasses import dataclass
import re


THINK_BLOCK_PATTERN = re.compile(r"<think\s*>(.*?)</think\s*>", flags=re.DOTALL | re.IGNORECASE)
OPEN_THINK_TAG_PATTERN = re.compile(r"<think\s*>", flags=re.IGNORECASE)
CLOSE_THINK_TAG_PATTERN = re.compile(r"</think\s*>", flags=re.IGNORECASE)
THINK_TAG_PATTERN = re.compile(r"</?think\s*>", flags=re.IGNORECASE)
# Model control markup only (Gemma 3 and Gemma 4), spelled out in the text.  Left in a stored reply it would become a
# real turn or channel boundary when the history goes through the chat template again.  Any other "<...>" is the reply's
# own text (code, comparisons, HTML examples).
CONTROL_TAG_PATTERN = re.compile(
    r"(?:<start_of_turn>|<\|turn>)(?:(?:user|model)[ \t]*(?:\n|$))?|</?end_of_turn>|</?(?-i:bos|eos|pad)>"
    r"|<\|(?:turn|channel|think|tool|tool_call|tool_response)\|?>|<(?:turn|channel|tool|tool_call|tool_response)\|>"
    r"|</?(?:think|thinking|thought)\b[^<>]*>",
    flags=re.IGNORECASE,
)

# A checkpoint without a chat template continues our plain "User: ... Assistant:" text and may write the next turns
# itself.  These rules cut that continuation and tidy such output; they never apply to a chat-template checkpoint.
PROMPT_LABEL_ECHO_PATTERN = re.compile(
    r"\n(?:Question|User|Assistant|Answer|Context|Instruction):", flags=re.IGNORECASE
)
ASSISTANT_SELF_ECHO_PATTERN = re.compile(
    r"\nAssistant\b.*", flags=re.IGNORECASE | re.DOTALL
)
LEADING_ANSWER_LABEL_PATTERN = re.compile(r"^Answer:\s*", flags=re.IGNORECASE)
PROJECT_NAME_VARIANT_PATTERN = re.compile(
    r"PROJECT-KAGAY?A|Project-Kageye", flags=re.IGNORECASE
)
REPEATED_COMMA_WORD_PATTERN = re.compile(
    r"\b([A-Za-z][A-Za-z-]*)(?:,\s*\1\b){2,}", flags=re.IGNORECASE
)


@dataclass(frozen=True)
class ProcessedResponse:
    visible_response: str
    hidden_thought: str


def continues_a_plain_prompt(provider: object) -> bool:
    """True only for a provider that says its checkpoint has no chat roles."""

    uses_roles = getattr(provider, "uses_chat_roles", None)
    return callable(uses_roles) and not uses_roles()


class ResponsePostprocessor:
    """Separate visible output from request-scoped private model output."""

    def process(self, response_text: str, *, plain_completion: bool = False) -> ProcessedResponse:
        """Hide thoughts and control markup; keep everything else as the model wrote it (#155).

        ``plain_completion`` is for a checkpoint without a chat template, see ``continues_a_plain_prompt``.
        """

        hidden_parts = [
            match.group(1).strip() for match in THINK_BLOCK_PATTERN.finditer(response_text)
        ]
        visible_response = THINK_BLOCK_PATTERN.sub("", response_text)

        # An unterminated opening tag makes the rest of the generation ambiguous.
        # Treat that tail as private rather than leaking it into visible output.
        opening = OPEN_THINK_TAG_PATTERN.search(visible_response)
        if opening is not None:
            hidden_tail = visible_response[opening.end() :].strip()
            if hidden_tail:
                hidden_parts.append(THINK_TAG_PATTERN.sub("", hidden_tail).strip())
            visible_response = visible_response[: opening.start()]

        # If only a closing tag survives, the prefix may be truncated private output.
        # Keep only the suffix after the boundary.
        closing = CLOSE_THINK_TAG_PATTERN.search(visible_response)
        if closing is not None:
            visible_response = visible_response[closing.end() :]

        visible_response = CONTROL_TAG_PATTERN.sub("", visible_response).strip()
        if plain_completion:
            visible_response = _tidy_plain_completion(visible_response)
        return ProcessedResponse(
            visible_response=visible_response,
            hidden_thought="\n".join(part for part in hidden_parts if part),
        )


def _tidy_plain_completion(text: str) -> str:
    text = PROMPT_LABEL_ECHO_PATTERN.split(text, maxsplit=1)[0].strip()
    text = ASSISTANT_SELF_ECHO_PATTERN.sub("", text).strip()
    text = LEADING_ANSWER_LABEL_PATTERN.sub("", text).strip()
    text = PROJECT_NAME_VARIANT_PATTERN.sub("PROJECT-HIORI", text).strip()
    return REPEATED_COMMA_WORD_PATTERN.sub(r"\1", text).strip(" ,")
