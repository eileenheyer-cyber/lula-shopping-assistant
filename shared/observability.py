# observability.py sets up tracing with Langfuse (https://langfuse.com).
#
# A trace shows what happened for one customer message: each model
# call (with model, tokens, cost and time) and each tool call (with
# its arguments and result). All messages of one conversation share
# a session ID, so Langfuse can show the whole chat.
#
# Tracing is on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
# are set and LANGFUSE_TRACING_ENABLED is not "false". Without them the
# assistant works exactly the same and nothing is sent.
#
# Privacy: customers sometimes type an email address or phone number
# into a chat. Both are masked before any data leaves the server.
# The shop's own address (service@luandla.de) stays readable.

import logging
import os
import re

from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch

load_dotenv()

# --------------------------------------------------
# 1. Masking of personal data
# --------------------------------------------------

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
SHOP_EMAIL_DOMAIN = "@luandla.de"

# Phone numbers start with + or 0 (German style: 0151 1234567,
# +49 151 1234567, (030) 123456). Requiring 9+ digits keeps prices,
# product IDs and dates (2026-12-22 has 8 digits) unmasked.
PHONE_CANDIDATE = re.compile(r"(?<![\w.])\(?(?:\+|0)\d[\d ()/.-]{5,}\d(?![\w])")
MIN_PHONE_DIGITS = 9


def _mask_email(match: re.Match) -> str:
    address = match.group(0)
    return address if address.lower().endswith(SHOP_EMAIL_DOMAIN) else "[email]"


def _mask_phone(match: re.Match) -> str:
    digits = sum(char.isdigit() for char in match.group(0))
    return "[phone]" if digits >= MIN_PHONE_DIGITS else match.group(0)


def mask_text(text: str) -> str:
    """Replace customer email addresses and phone numbers in a text."""
    text = EMAIL_PATTERN.sub(_mask_email, text)
    return PHONE_CANDIDATE.sub(_mask_phone, text)


def mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult | None:
    """
    Called by Langfuse just before a batch of trace data is sent.
    Returns replacements only for text attributes that contained
    personal data. Must never fail: an error would drop the batch.
    """
    patches = {}
    for identifier, span in params.spans.items():
        replacements = {}
        for key, value in span.attributes.items():
            if isinstance(value, str):
                masked = mask_text(value)
            elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
                masked = [mask_text(v) for v in value]
                masked = masked if masked != list(value) else value
            else:
                continue
            if masked != value:
                replacements[key] = masked
        if replacements:
            patches[identifier] = OtelSpanPatch(set_attributes=replacements)
    return MaskOtelSpansResult(span_patches=patches) if patches else None


# --------------------------------------------------
# 2. The Langfuse client
# --------------------------------------------------

def tracing_enabled() -> bool:
    has_keys = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    switched_off = os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower() == "false"
    return has_keys and not switched_off


TRACING_ENABLED = tracing_enabled()

if not TRACING_ENABLED:
    # Without keys Langfuse logs an "Authentication error" warning.
    # Here that is expected (tracing is off on purpose), so only real
    # errors are shown.
    logging.getLogger("langfuse").setLevel(logging.ERROR)

# Created once, before any traced call. The Langfuse OpenAI wrapper
# (langfuse.openai) reuses this client, so masking applies to model
# calls as well. Environment: "development" on the Mac, "production"
# on the server (set LANGFUSE_TRACING_ENVIRONMENT there), so test
# traces never mix with real customer conversations.
langfuse = Langfuse(
    tracing_enabled=TRACING_ENABLED,
    environment=os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "development"),
    mask_otel_spans=mask_otel_spans,
)
