"""PII redaction applied to span payloads before they are stored.

Conservative patterns (emails, phone numbers, card numbers that pass Luhn,
API-key-like secrets). Redaction runs at ingest on the server, and can also run
in-process before spans leave the application.
"""
from __future__ import annotations

import re
from typing import Any

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# digit-boundary lookarounds stop it matching a slice of a longer number
PHONE = re.compile(r"(?<!\w)(?<!\d[\s.-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?"
                   r"\d{3,4}[\s.-]?\d{3,4}(?!\w)(?![\s.-]?\d)")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
SECRET = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b|\bAKIA[0-9A-Z]{16}\b")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def redact_text(s: str) -> str:
    s = SECRET.sub("[SECRET]", s)
    s = EMAIL.sub("[EMAIL]", s)

    def card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group(0)

    s = CARD.sub(card, s)

    def phone(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[PHONE]" if 10 <= len(digits) <= 15 else m.group(0)

    return PHONE.sub(phone, s)


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value
