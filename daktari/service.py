"""One note in, one explained answer out. Shared by the website and the command line."""
from __future__ import annotations

from . import offline
from .llm import AIUnavailable, GroqCoder
from .mms import MMS
from .redact import redact
from .retrieve import Retriever, load_synonyms
from .text import clean, tokens

MIN_NOTE, MAX_NOTE = 8, 12_000


def category(code: str) -> str:
    return code.split(".", 1)[0]


class Service:
    def __init__(self):
        self.mms = MMS()
        self.retriever = Retriever(self.mms)
        self.ai = GroqCoder(self.mms, self.retriever)
        load_synonyms()

    def code(self, text: str, use_ai: bool = False, who: str = "cli", guard=None) -> dict:
        base = [c for c, _ in offline.rank(self.mms, self.retriever, text, 3)]
        codes, found, notice = base, None, None
        if use_ai:
            notice = guard.ai_block(who) if guard and self.ai.available else None
            if not notice:
                try:
                    found = self.ai.code(redact(text), guard.ai_global_ok if guard else (lambda: True))
                    codes = found["codes"]
                except AIUnavailable as e:
                    notice = e.reason
        codes = list(dict.fromkeys(codes + base))[:3]
        check, why = self._check(codes, base, found)
        return {
            "engine": "ai" if found else "search", "notice": notice,
            "check": check, "why": why,
            "diagnosis": found["diagnosis"] if found else None,
            "evidence": found["evidence"] if found else None,
            "codes": [self._describe(c, text) for c in codes],
        }

    @staticmethod
    def _check(codes: list[str], base: list[str], found: dict | None) -> tuple[str, str]:
        """How much checking the first code needs. Nothing here is ever "no need to check"."""
        if not codes:
            return "none", "Nothing in this note matched an ICD-11 term."
        if not found:
            return "review", "Matched by word search only. Read the alternatives before using a code."
        if codes[0] == (base or [None])[0] and found["evidence"]:
            return "agree", "The AI and the word search chose this code separately, and the quote is in the note."
        if base and category(codes[0]) == category(base[0]):
            return "detail", f"Both methods agree on the condition but not the detail. Word search chose {base[0]}."
        return "review", "The AI and the word search disagree. Check this one closely."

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
