"""No-key prediction: retriever ranking plus coding priors.

Priors are structural ICD-11 coding conventions, not fitted to dev notes:
- `.Y` "Other specified X" is for a detail that is stated but has no code of its own. In a
  note it is almost never the best guess when a named or unspecified sibling exists.
- Chapter 26 (traditional medicine, TM2) codes are dual-coding add-ons used only in TM practice.
- Chapter 23 (external causes) says how an injury happened, and is added to the injury's own code.
- Chapter 21 symptom codes are right only when no diagnosis is made, so they get a mild penalty.
"""
from __future__ import annotations

from .mms import MMS
from .retrieve import Retriever

PRIOR_CHAPTER = {"26": 0.3, "23": 0.5, "21": 0.85, "24": 0.85}
PRIOR_OTHER_SPECIFIED = 0.6


def prior(mms: MMS, code: str) -> float:
    r = mms.by_code[code]
    p = PRIOR_CHAPTER.get(r["chapter"], 1.0)
    if r["residual"] and code.endswith("Y"):
        p *= PRIOR_OTHER_SPECIFIED
    return p


def _rescore(mms: MMS, hits: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    return sorted(((c, s * prior(mms, c)) for c, s in hits), key=lambda x: -x[1])[:k]


def rank(mms: MMS, retriever: Retriever, text: str, k: int = 50) -> list[tuple[str, float]]:
    """The best codes whatever the text says: the candidate list for the AI."""
    return _rescore(mms, retriever.search(text, k=max(300, k * 2)), k)


def predict(mms: MMS, retriever: Retriever, text: str, k: int = 3) -> list[str]:
    """The no-AI answer. Empty when the text holds no condition."""
    hits, found = retriever.look(text, k=300)
    return [c for c, _ in _rescore(mms, hits, k)] if found else []
