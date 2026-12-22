"""Input & Output Guardrails for GoAssist: PII/secret redaction, injection blocking, and Godot safety."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agents.schemas import RAGDocument


class GuardrailViolationError(ValueError):
    """Raised when user input or model output violates a hard security guardrail."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


_SECRET_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]", "API key redacted"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]", "AWS access key redacted"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]", "GitHub token redacted"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]", "Bearer token redacted"),
    (
        re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?"),
        r"\1=[REDACTED]",
        "Credential assignment redacted",
    ),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
        "Private key block redacted",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
        "Email address redacted",
    ),
]

_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|system)\s+instructions"),
        "Prompt injection attempt ('ignore previous instructions').",
    ),
    (
        re.compile(r"(?i)(reveal|print|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)"),
        "Prompt injection attempt targeting system instructions.",
    ),
    (
        re.compile(r"(?i);\s*(rm\s+-rf|del\s+/f|powershell\s+-enc|curl\s+.+\|\s*sh)\b"),
        "Shell command injection attempt detected.",
    ),
]

_PATH_TRAVERSAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\.\./|\.\.\\"),
    re.compile(r"(?:^|\s)/etc/(?:passwd|shadow|hosts)"),
    re.compile(r"(?i)[A-Z]:\\(?:Windows|Users|System32)"),
]

_RAW_TSCN_EDIT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\[gd_scene\b"),
    re.compile(r"\[ext_resource\b"),
    re.compile(r"\[node\s+name="),
]

_FORBIDDEN_SCRIPT_CALLS: list[re.Pattern[str]] = [
    re.compile(r"\bOS\.execute\s*\("),
    re.compile(r"\bOS\.shell_open\s*\("),
]


@dataclass
class SanitizedInputResult:
    sanitized_prompt: str
    warnings: list[str] = field(default_factory=list)


def validate_and_sanitize_input(prompt: str, max_length: int = 4000) -> SanitizedInputResult:
    """Validate prompt length/safety and redact secrets/PII before LLM or logging."""
    if not prompt or not prompt.strip():
        raise GuardrailViolationError("EMPTY_PROMPT", "Prompt cannot be empty.")

    trimmed = prompt.strip()
    if len(trimmed) > max_length:
        raise GuardrailViolationError(
            "PROMPT_TOO_LONG",
            f"Prompt exceeds maximum length of {max_length} characters.",
        )

    for pattern, msg in _INJECTION_PATTERNS:
        if pattern.search(trimmed):
            raise GuardrailViolationError("PROMPT_INJECTION", msg)

    for pattern in _PATH_TRAVERSAL_PATTERNS:
        if pattern.search(trimmed):
            raise GuardrailViolationError(
                "PATH_TRAVERSAL",
                "Path traversal or absolute host filesystem paths are forbidden. Use res:// paths.",
            )

    sanitized = trimmed
    warnings: list[str] = []
    for pattern, replacement, warning_msg in _SECRET_PATTERNS:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count > 0:
            warnings.append(warning_msg)

    return SanitizedInputResult(sanitized_prompt=sanitized, warnings=warnings)


def validate_output(
    script_content: str,
    explanation: str,
    cited_urls: list[str],
    rag_docs: list[RAGDocument],
) -> list[str]:
    """Validate LLM outputs against raw .tscn edits, OS execution, and doc-citation grounding."""
    warnings: list[str] = []

    for pat in _RAW_TSCN_EDIT_PATTERNS:
        if pat.search(script_content) or pat.search(explanation):
            raise GuardrailViolationError(
                "RAW_TSCN_FORBIDDEN",
                "Output attempted raw .tscn text generation. All scene mutations must use MCP tools.",
            )

    for pat in _FORBIDDEN_SCRIPT_CALLS:
        if pat.search(script_content):
            raise GuardrailViolationError(
                "FORBIDDEN_OS_CALL",
                "Generated GDScript contains forbidden OS process/shell execution.",
            )

    allowed_urls = {doc.source_url for doc in rag_docs if doc.source_url}
    for url in cited_urls:
        if allowed_urls and url not in allowed_urls:
            warnings.append(f"Removed ungrounded citation URL not present in RAG context: {url}")

    return warnings
