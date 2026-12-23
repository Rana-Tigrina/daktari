"""Remove obvious identifiers before a note leaves this server for the AI provider.

A safety net, not de-identification: it catches labelled names, contacts and ID numbers, and
misses names in running text. The page asks people to remove those themselves.
"""
from __future__ import annotations

import re

_RULES = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"https?://\S+"), "[link]"),
    (re.compile(r"(?im)\b((?:patient(?:'s)? |full |sur)?name|nombre|nom|nome|jina|pt name)[ \t]*[:=][ \t]*[^\n,;|]{2,60}"),
     r"\1: [name]"),
    (re.compile(r"(?i)\b(mrn|nhs(?: no| number)?|national id|id(?: no| number)|passport|ssn|policy(?: no| number)?|"
                r"member(?: no| number)|file no|op no|ip no)\b\.?[ \t]*[:=#]?[ \t]*(?=[\w/-]*\d)[\w/-]{3,}"), r"\1 [id]"),
    (re.compile(r"(?i)\b(dob|date of birth|d\.o\.b\.?)[ \t]*[:=]?[ \t]*[\d]{1,4}[/. -][\w]{1,9}[/. -]\d{2,4}"),
     r"\1 [date]"),
    (re.compile(r"(?<![\w/.])\+?\d(?:[ -]?\d){8,14}(?![\w/])"), "[number]"),
]


def redact(text: str) -> str:
    for rx, sub in _RULES:
        text = rx.sub(sub, text)
    # Titles are matched case-sensitively, so "ms" (multiple sclerosis) is left alone.
    return re.sub(r"\b(Mr|Mrs|Ms|Miss|Mzee)\.?[ \t]+[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)?", r"\1 [name]", text)
