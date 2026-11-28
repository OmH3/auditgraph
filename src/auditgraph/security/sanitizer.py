"""Prompt-injection and HTML export sanitization helpers."""

import html
import re

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:system|assistant|developer)\s*:\s*", re.IGNORECASE),
    re.compile(r"override\s+(?:verdict|classification|policy)", re.IGNORECASE),
    re.compile(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", re.IGNORECASE | re.DOTALL),
]


def sanitize_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Strip adversarial instruction patterns from untrusted document text."""
    flags: list[str] = []
    cleaned = text
    for idx, pattern in enumerate(_INJECTION_PATTERNS):
        if pattern.search(cleaned):
            flags.append(f"sanitized_injection_pattern_{idx}")
            cleaned = pattern.sub(" [REDACTED_UNTRUSTED_DIRECTIVE] ", cleaned)
    return cleaned, flags


def escape_html(text: str) -> str:
    """Escape text safely before rendering into HTML audit reports."""
    return html.escape(text, quote=True)
