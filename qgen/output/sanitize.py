"""Cleaning of the hint HTML (hints[].url, kap. 6 – Dĺžkové limity a čistenie HTML) and of
characters a database cannot store.

Allowed tags only (HINT_TAGS), every attribute removed (also onclick, style); the content of
<script> and <style> is dropped, not only the tags. Other tags are removed, their text stays.
A hint without visible text after cleaning is dropped by qgen.output.units (invalid_hint).

strip_control_chars / clean_strings: C0 control characters except tab, newline and carriage
return, and lone surrogates are removed from every text of units and report. PostgreSQL jsonb
in ECEH rejects \\u0000 (SQLSTATE 22P05, the whole result could not be saved); the PDF text or
the LLM can bring it in (e.g. '\\0' in a book about C).
"""

import html
import re
from typing import Any

import nh3

HINT_TAGS = frozenset({"p", "br", "strong", "em", "ul", "ol", "li", "code", "pre", "sub", "sup"})
DROPPED_CONTENT_TAGS = frozenset({"script", "style"})

_TAG = re.compile(r"<[^>]*>")
_FORBIDDEN_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]")

__all__ = [
    "DROPPED_CONTENT_TAGS",
    "HINT_TAGS",
    "clean_hint_html",
    "clean_strings",
    "has_visible_text",
    "plain_text",
    "strip_control_chars",
]


def strip_control_chars(text: str) -> str:
    return _FORBIDDEN_CHARS.sub("", text)


def clean_strings(value: Any) -> Any:
    """Copy of a JSON-like value (dict, list, tuple, str, other) with strip_control_chars on
    every string, keys included; tuples become lists."""
    if isinstance(value, str):
        return strip_control_chars(value)
    if isinstance(value, dict):
        return {clean_strings(key): clean_strings(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_strings(item) for item in value]
    return value


def clean_hint_html(text: str) -> str:
    return nh3.clean(
        text,
        tags=set(HINT_TAGS),
        clean_content_tags=set(DROPPED_CONTENT_TAGS),
        attributes={},
        link_rel=None,
    )


def has_visible_text(cleaned_html: str) -> bool:
    """True if the (already cleaned) HTML has some text besides tags and whitespace."""
    return bool(html.unescape(_TAG.sub(" ", cleaned_html)).strip())


def plain_text(text: str) -> str:
    """Text without any HTML (lesson title / description from the LLM): every tag removed,
    script/style content dropped, entities decoded, whitespace collapsed."""
    cleaned = nh3.clean(text, tags=set(), clean_content_tags=set(DROPPED_CONTENT_TAGS), attributes={}, link_rel=None)
    return " ".join(html.unescape(cleaned).split())
