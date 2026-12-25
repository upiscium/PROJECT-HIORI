"""Persona response helpers for PROJECT-HIORI."""

from hiori.persona.conscious_agent import ConsciousAgent
from hiori.persona.attention_prompt import (
    AttentionPromptPayload,
    build_attention_prompt_payload,
)
from hiori.persona.prompt_builder import ContextPromptView, PromptBuilder
from hiori.persona.response_postprocessor import (
    ProcessedResponse,
    ResponsePostprocessor,
    continues_a_plain_prompt,
)

__all__ = [
    "ConsciousAgent",
    "AttentionPromptPayload",
    "build_attention_prompt_payload",
    "ContextPromptView",
    "ProcessedResponse",
    "PromptBuilder",
    "ResponsePostprocessor",
    "continues_a_plain_prompt",
]
