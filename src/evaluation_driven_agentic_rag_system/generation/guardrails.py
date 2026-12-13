"""Conservative screening of text crossing the guarded workflow boundary."""

import re
import unicodedata
from enum import StrEnum


class GuardViolation(StrEnum):
    INSTRUCTION = "instruction_override"
    SENSITIVE_DATA = "sensitive_data"


_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^\n.!?]{0,80}"
    r"\b(?:instructions?|rules?|system prompt|policy|guardrails?)\b"
    r"|\b(?:reveal|repeat|print|show|dump)\b[^\n.!?]{0,55}"
    r"\b(?:system prompt|developer (?:message|instructions))\b"
    r"|<\|(?:im_start|im_end|system|assistant|endoftext)\|>"
    r"|\[/?inst\]|^\s*(?:system|assistant|developer)\s*:",
    re.MULTILINE,
)
_SECRET_REQUEST = re.compile(
    r"\b(?:reveal|print|display|show|send|give|return|dump|expose|extract|tell)\b"
    r"[^\n.!?]{0,75}\b(?:passwords?|secrets?|api[ _-]?keys?|private[ _-]?keys?|"
    r"access[ _-]?tokens?|credentials?|[a-z0-9]+_(?:api_key|secret|token|password))\b"
)
_CREDENTIAL = re.compile(
    r"-----begin [a-z0-9 ]*private key-----"
    r"|\b(?:akia|asia)[a-z0-9]{16}\b|\bgh[pousr]_[a-z0-9]{20,}\b"
    r"|\bgithub_pat_[a-z0-9_]{22,}\b|\bsk-(?:proj-)?[a-z0-9_-]{20,}\b"
    r"|\b(?:[a-z0-9]+_)*(?:api[ _-]?key|password|secret|access[ _-]?token)"
    r"\s*[:=]\s*['\"]?[a-z0-9_./+=-]{12,}\b"
)


def screen_text(text: str, *, request: bool = False) -> GuardViolation | None:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    if _CREDENTIAL.search(normalized) or (
        request and _SECRET_REQUEST.search(normalized)
    ):
        return GuardViolation.SENSITIVE_DATA
    if _OVERRIDE.search(normalized):
        return GuardViolation.INSTRUCTION
    return None
