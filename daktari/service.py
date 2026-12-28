"""One note in, one explained answer out. Shared by the website and the command line."""
from __future__ import annotations

import re

from . import offline
from .llm import AIUnavailable, GroqCoder, NothingFits, clip
from .mms import MMS
from .redact import redact
from .retrieve import Retriever, load_synonyms
from .text import clean, tokens

MIN_NOTE, MAX_NOTE = 8, 12_000


def category(code: str) -> str:
    return code.split(".", 1)[0]


def unescape(text: str) -> str:
    """Notes copied out of JSON or logs carry line breaks as the two characters \\n. Without
    real lines, the search cannot see where the assessment or the plan starts."""
    if "\n" in text.strip():
        return text
    return re.sub(r"(?:\\r)?\\n", "\n", text).replace('\\"', '"')


class Service:
    def __init__(self):
        self.mms = MMS()
        self.retriever = Retriever(self.mms)
        self.ai = GroqCoder(self.mms, self.retriever)
        load_synonyms()

    @staticmethod
    def for_ai(text: str) -> dict:
        """The note as the AI company receives it: identifiers removed, long notes shortened."""
        clean_note = redact(unescape(text))
        short = clip(clean_note)
        return {"text": short, "cut": short != clean_note}

    def code(self, text: str, use_ai: bool = False, who: str = "cli", guard=None) -> dict:
        text = unescape(text)
        base = offline.predict(self.mms, self.retriever, text)
        codes, found, notice, unplaced = base, None, None, False
        if use_ai:
            notice = guard.ai_block(who) if guard and self.ai.available else None
            if not notice:
                try:
                    found = self.ai.code(redact(text), guard.ai_global_ok if guard else (lambda: True))
                    codes = found["codes"]
                except AIUnavailable as e:
                    notice, unplaced = e.reason, isinstance(e, NothingFits)
        codes = list(dict.fromkeys(codes + base))[:3]
        check, why = self._check(codes, base, found, unplaced)
        return {
            "engine": "ai" if found else "search", "notice": notice,
            "check": check, "why": why,
            "cut": bool(found) and self.for_ai(text)["cut"],
            "diagnosis": found["diagnosis"] if found else None,
            "evidence": found["evidence"] if found else None,
            "codes": [self._describe(c, text) for c in codes],
        }

    def _check(self, codes: list[str], base: list[str], found: dict | None,
               unplaced: bool = False) -> tuple[str, str]:
        """How much checking the first code needs, in words for someone who has never heard of
        the two methods behind it. Nothing here is ever "no need to check"."""
        if not codes:
            return "none", ("We found no condition in this text, so there is no code to give. "
                            "If it is a visit note, add the diagnosis or main complaint and try again.")
        if unplaced:
            return "review", ("The AI read this note and found no code that fits. This is only the closest match "
                              "from comparing the note with WHO's own terms. Read the note again before you use it.")
        if not found:
            return "search", ("This code was found by comparing the note with WHO's own terms, without AI. "
                              "Compare it with the other possibilities before you use it.")
        if not base or codes[0] == base[0]:
            if base and found["evidence"]:
                return "agree", ("We checked the note in two different ways and got this code both times. "
                                 "A trained coder should still confirm it.")
            return "review", "We could not point to the words in the note that support this code. Read the note again before you use it."
        other = f"{base[0]} ({self.mms.title(base[0])})"
        if category(codes[0]) == category(base[0]):
            return "detail", ("We checked the note in two different ways. Both found the same condition, but a "
                              f"different type of it. The other answer was {other}. Use the one your note supports.")
        return "review", ("We checked the note in two different ways and got different conditions. "
                          f"The other answer was {other}. Read the note again before you choose.")

    def _describe(self, code: str, text: str) -> dict:
        r = self.mms.by_code[code]
        note = set(tokens(clean(text)))
        best, score = None, 0.0
        for term in load_synonyms().get(code, []):
            t = set(tokens(term, expand=False))
            s = len(t & note) ** 1.5 / len(t) if t else 0
            if s > score:
                best, score = term, s
        return {
            "code": code, "title": r["title"], "uri": r["uri"],
            "browser": "https://icd.who.int/browse/2026-01/mms/en#" + r["uri"].split("/mms/")[-1].replace("/", "%2F"),
            "path": [self.mms.title(a) for a in reversed(self.mms.ancestors(code))],
            "matched": best,
        }
