"""Personal-data protection helpers (BR-06 / TR-07).

PII is stored only in the application database. Everything that leaves the
service for logging, the audit trail, or an LLM prompt is passed through
``redact`` so that e-mail addresses and phone numbers are masked.
"""
from __future__ import annotations

import re
from typing import Any

EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
# International numbers (+971 50 123 4567) or long digit runs; dates/timestamps are not matched.
PHONE_RE = re.compile(r"(?<![\w-])(\+\d[\d\s-]{7,}\d|\d{10,})(?![\w-])")


def mask_email(email: str | None) -> str:
    if not email:
        return ""
    m = EMAIL_RE.fullmatch(email.strip())
    if not m:
        return "***"
    return f"{m.group(1)}***{m.group(3)}"


def _mask_phone(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(1))
    return "*" * max(len(digits) - 2, 0) + digits[-2:]


def redact_text(text: str) -> str:
    text = EMAIL_RE.sub(lambda m: f"{m.group(1)}***{m.group(3)}", text)
    text = PHONE_RE.sub(_mask_phone, text)
    return text


def redact(value: Any) -> Any:
    """Recursively redact strings inside dicts/lists."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value
