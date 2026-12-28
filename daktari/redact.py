"""Remove identifiers before a note leaves this server for the AI provider.

A safety net, not de-identification. It catches labelled names ("Patient: ..."), names next to a
title or an age, contacts, addresses, birth dates and ID numbers. A bare first name in running
text ("Rahul fell today") is still missed unless the note also gives it with a label. The page
shows the cleaned text on request, and asks people to remove names themselves.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

_CONTACTS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"https?://\S+"), "[link]"),
    (re.compile(r"(?i)\b((?:address|addr)[ \t]*[:=]|(?:lives|resides|residing) at)[ \t]*\w[^\n]*?(?=\.(?:\s|$)|\n|$)"),
     r"\1 [address]"),
    (re.compile(r"(?i)\b(mrn|uhid|nhs(?: no| number)?|national id|id(?: no| number)|passport|ssn|policy(?: no| number)?|"
                r"member(?: no| number)|(?:file|op|ip|reg|hospital)(?: no| number))\b\.?[ \t]*[:=#]?[ \t]*"
                r"(?=[\w/-]*\d)[\w/-]{3,}(?:[ ]\d{3,}(?![\w/.]))*"), r"\1 [id]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[id]"),  # Indian PAN card
    (re.compile(r"(?i)\b(dob|date of birth|d\.o\.b\.?|born(?: on)?)[ \t]*[:=]?[ \t]*[\d]{1,4}[/. -][\w]{1,9}[/. -]\d{2,4}"),
     r"\1 [date]"),
    (re.compile(r"\(0\d{1,4}\)[ -]?\d(?:[ -]?\d){5,9}(?![\w/])"), "[number]"),
    (re.compile(r"(?<![\w/.])\+?\d(?:[ -]?\d){8,14}(?![\w/])"), "[number]"),
]

_CAP = r"[A-Z\u00c0-\u00de][^\W\d_]+(?:['’-][^\W\d_]+)*|O['’][A-Z][a-z]+"
_NAME = rf"(?:{_CAP})(?:[ \t]+(?:{_CAP})){{0,3}}"
_TWO = rf"(?:{_CAP})(?:[ \t]+(?:{_CAP})){{1,3}}"
_AGE = r"\d{1,3}[ \t]*(?:[MF]\b|y\b|yo\b|y/o|yr|year|J\b|ans\b|a[nñ]os|anos)"
_PERSON = r"(?i:pt|patient|patientin|patiente|paciente|mgonjwa)"
_NAMES = [  # each has a group "name"
    # A label that can only mean a name: any case, any script.
    re.compile(r"(?i:\b(?:(?:patient(?:'s)?|full|sur|pt|first|last)[ \t]*name|name(?:[ \t]+of[ \t]+(?:the[ \t]+)?patient)?|"
               r"nombre|nom|nome|jina)|الاسم|नाम)[ \t]*(?:[:=]|[ \t]-)[ \t]*"
               rf"(?P<name>{_NAME}|[^\W\d_]{{2,}}(?:[ \t]+[^\W\d_]{{2,}})?)"),
    # "Patient:" also starts a line of a conversation, so an age or the end of the line must follow.
    re.compile(rf"\b{_PERSON}[ \t]*:[ \t]*(?P<name>{_NAME})(?=[ \t]*[,(]?[ \t]*{_AGE})"),
    re.compile(rf"\b{_PERSON}[ \t]+(?P<name>{_TWO})"),
    re.compile(r"\b(?i:consultant|clinician|physician|surgeon|nurse|gp|seen by|referred by|mother|father|wife|husband|son|"
               rf"daughter|brother|sister|next of kin|nok|guardian|carer|contact)[ \t]*:[ \t]*(?P<name>{_TWO})"),
    re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Mzee|Dr|Prof|Herr|Frau|Mme|Sra?|Shri|Smt)\b\.?[ \t]+(?P<name>{_NAME})"),
    re.compile(r"\b(?:mr|mrs)\b\.?[ \t]+(?P<name>[a-z]{3,})"),
    re.compile(rf"\b(?P<name>{_TWO})(?=[ \t]*,[ \t]*{_AGE}|[ \t]*\([ \t]*{_AGE}|[ \t]+is[ \t]+an?[ \t]+{_AGE})"),
]
# Only when the note is not a conversation: "Patient: Guten Morgen" is speech.
_LABELLED = re.compile(rf"\b{_PERSON}[ \t]*:[ \t]*(?P<name>{_TWO})")
_SPEAKER = re.compile(rf"(?m)^\s*{_PERSON}[ \t]*:")
# Capitalised words that open a sentence or a turn in a conversation, and surnames that are also
# common clinical words.
_NOT_NAMES = set("""yes no not okay ok thank thanks good hello hi sorry please since still doctor nurse patient she he it
i my the this that his her has had have was is denies reports presents complains states alert well stable came seen known
new old herr doktor male female man woman boy girl lady gentleman today yesterday monday tuesday wednesday thursday friday saturday
sunday january february march april june july august september october november december worsening recurrent referred
review follow""".split())
_SURNAMES = {"brown", "white", "long", "young", "hand", "park", "foot"}


@lru_cache(maxsize=1)
def _clinical() -> frozenset[str]:
    """Words that WHO uses in many terms ("gout", "Hodgkin"), so they are not taken for names."""
    from .retrieve import load_synonyms
    n = Counter(w for terms in load_synonyms().values() for t in terms for w in set(re.findall(r"[a-z]+", t.lower())))
    return frozenset(w for w, k in n.items() if k >= 20) - _SURNAMES


def _is_name(text: str) -> bool:
    words = [w.lower() for w in re.split(r"[^\w]+", text) if len(w) > 2 or not w.isascii()] or [text.lower()]
    return not any(w in _NOT_NAMES or w in _clinical() for w in words)


def redact(text: str) -> str:
    for rx, sub in _CONTACTS:
        text = rx.sub(sub, text)
    found: set[str] = set()

    def hide(m: re.Match) -> str:
        name = m.group("name")
        if not _is_name(name):
            return m.group(0)
        found.update(w for w in name.split() if len(w) > 2)
        a, b = m.start("name") - m.start(), m.end("name") - m.start()
        return m.group(0)[:a] + "[name]" + m.group(0)[b:]

    for rx in _NAMES + ([_LABELLED] if len(_SPEAKER.findall(text)) < 2 else []):
        text = rx.sub(hide, text)
    for w in sorted(found, key=len, reverse=True):  # the same person, named again without a label
        text = re.sub(rf"(?<!\w){re.escape(w)}(?!\w)", "[name]", text)
    return text
