"""One note in, one explained answer out. Shared by the website and the command line."""
from __future__ import annotations

import re

from . import offline
from .llm import AIUnavailable, GroqCoder, NothingFits, clip
from .mms import MMS
from .redact import redact
from .retrieve import Retriever, load_synonyms
from .text import clean, gloss, tokens

MIN_NOTE, MAX_NOTE = 8, 12_000


# What each level meant on test notes the engine had never seen (offline.py has the counts).
SURE = {
    "high": ("The search found one clear match, without AI. On our test notes, answers like this were right "
             "about 8 times in 10. A trained coder should still confirm it."),
    "medium": ("The search found a likely match, without AI. On our test notes, answers like this were right "
               "about 4 times in 10. Compare it with the other possibilities."),
    "type": ("The search is fairly sure of the condition, but not of its exact type. On our test notes, answers like "
             "this named the right condition 8 times in 10 and the exact code 5 times in 10. Choose the type "
             "your note supports."),
    "low": ("The search is guessing here, without AI. On our test notes, answers like this were right only about "
            "1 time in 4. Read the note again, or add the diagnosis in plain words."),
    "named": ("The note names this condition, and WHO lists these words under this code. On our everyday test notes, "
              "answers like this were right about 8 times in 10, but much less often for rare conditions. A trained "
              "coder should confirm it."),
    "mentioned": ("The note mentions this outside the diagnosis. On our everyday test notes, answers like this were "
                  "right about 6 times in 10. Keep it only if it was treated or checked at this visit."),
}
LEFT_OUT = ("The note names this condition, but the AI did not list it. Keep it only if it was treated or checked at "
            "this visit.")

UNPLACED = ("The AI read this note and found no code that fits. This is only the closest match "
            "from comparing the note with WHO's own terms. Read the note again before you use it.")
NO_CONDITION = ("We found no condition in this text, so there is no code to give. "
                "If it is a visit note, add the diagnosis or main complaint and try again.")


def category(code: str) -> str:
    return code.split(".", 1)[0]


def unescape(text: str) -> str:
    """Notes copied out of JSON or logs carry line breaks as the two characters \\n. Without
    real lines, the search cannot see where the assessment or the plan starts."""
    if "\n" not in text.strip():
        text = re.sub(r"(?:\\r)?\\n", "\n", text).replace('\\"', '"')
    # Long runs of blank space say nothing, and some patterns get very slow on them.
    return re.sub(r"\s*\n\s*\n\s*", "\n\n", re.sub(r"[^\S\n]{3,}", "  ", text))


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
        """Every condition in the note, main one first. The first one is repeated at the top level."""
        text = unescape(text)
        search = offline.conditions(self.mms, self.retriever, text)
        found, notice, unplaced = [], None, False
        if use_ai:
            notice = guard.ai_block(who) if guard and self.ai.available else None
            if not notice:
                try:
                    found = self.ai.code(redact(text), guard.ai_global_ok if guard else (lambda: True))["conditions"]
                except AIUnavailable as e:
                    notice, unplaced = e.reason, isinstance(e, NothingFits)
        if found:
            out = [self._from_ai(x, search, i == 0) for i, x in enumerate(found)]
            have = {category(x["codes"][0]) for x in found}
            out += [self._from_search(x, "left_out", LEFT_OUT) for x in search
                    if x["level"] == "named" and category(x["codes"][0]) not in have]
        else:
            out = [self._from_search(x, x["level"], SURE[x["level"]]) for x in search]
            if out and unplaced:
                out = [{**out[0], "check": "review", "why": UNPLACED}]
        for x in out:
            x["codes"] = [self._describe(c, text) for c in x["codes"]]
        first = out[0] if out else {"check": "none", "why": NO_CONDITION, "codes": [], "diagnosis": None, "evidence": None}
        return {"engine": "ai" if found else "search", "notice": notice, "conditions": out,
                "cut": bool(found) and self.for_ai(text)["cut"],
                **{k: first[k] for k in ("codes", "check", "why", "diagnosis", "evidence")}}

    @staticmethod
    def _from_search(x: dict, check: str, why: str) -> dict:
        return {"codes": x["codes"], "check": check, "why": why, "words": x["words"], "diagnosis": None, "evidence": None}

    def _from_ai(self, x: dict, search: list[dict], main: bool) -> dict:
        """One condition from the AI, compared with the search's answer for the same condition."""
        codes = x["codes"]
        twin = (next((s for s in search if s["codes"][0] == codes[0]), None)
                or next((s for s in search if category(s["codes"][0]) == category(codes[0])), None)
                or (search[0] if main and search else None))
        base = twin["codes"] if twin else []
        check, why = self._check(codes, base, bool(x["evidence"]))
        return {"codes": list(dict.fromkeys(codes + base))[:3], "check": check, "why": why,
                "words": x["evidence"] or (twin["words"] if twin and twin["codes"][0] == codes[0] else ""),
                "diagnosis": x["diagnosis"], "evidence": x["evidence"]}

    def _check(self, codes: list[str], base: list[str], quoted: bool) -> tuple[str, str]:
        """How much checking an AI code needs, in words for someone who has never heard of the
        two methods behind it. Nothing here is ever "no need to check"."""
        if not base:
            return "review", ("Only the AI found this condition. The search did not. Read the note again before you use it.")
        if codes[0] == base[0]:
            if quoted:
                return "agree", ("We checked the note in two different ways and got this code both times. "
                                 "A trained coder should still confirm it.")
            return "review", "We could not point to the words in the note that support this code. Read the note again before you use it."
        other = f"{base[0]} ({self.mms.title(base[0])})"
        if category(codes[0]) == category(base[0]):
            return "detail", ("We checked the note in two different ways. Both found the same condition, but a "
                              f"different type of it. The other answer was {other}. Use the one your note supports.")
        return "review", ("We checked the note in two different ways and got different conditions. "
                          f"The other answer was {other}. Read the note again before you choose.")

    def find(self, q: str, k: int = 12) -> list[dict]:
        """Codes for the box where a coder looks for another one: by code, or by words."""
        start = q.strip().upper()
        if re.fullmatch(r"(?=.*\d)[0-9A-Z]{2,4}(\.[0-9A-Z]{0,3})?", start):
            hits = sorted((c for c, r in self.mms.by_code.items() if r["leaf"] and c.startswith(start)),
                          key=lambda c: (not c.endswith("Z"), c))
            if hits:
                return [self._link(c) for c in hits[:k]]
        return [self._link(c) for c, _ in offline.rank(self.mms, self.retriever, q, k, self.retriever.search_terms([gloss(q)], 100))]

    def _link(self, code: str) -> dict:
        r = self.mms.by_code[code]
        return {"code": code, "title": r["title"],
                "browser": "https://icd.who.int/browse/2026-01/mms/en#" + r["uri"].split("/mms/")[-1].replace("/", "%2F")}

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
            **self._link(code), "uri": r["uri"],
            "path": [self.mms.title(a) for a in reversed(self.mms.ancestors(code))],
            "matched": best,
        }
