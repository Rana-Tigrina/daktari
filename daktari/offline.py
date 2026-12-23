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

FALLBACK = ["CA07.0", "1A40.Z", "GC08.Z"]  # only if retrieval returns nothing (empty note)


def prior(mms: MMS, code: str) -> float:
    r = mms.by_code[code]
    p = PRIOR_CHAPTER.get(r["chapter"], 1.0)
    if r["residual"] and code.endswith("Y"):
        p *= PRIOR_OTHER_SPECIFIED
    return p


def rank(mms: MMS, retriever: Retriever, text: str, k: int = 50) -> list[tuple[str, float]]:
    hits = retriever.search(text, k=max(300, k * 2))
    rescored = sorted(((c, s * prior(mms, c)) for c, s in hits), key=lambda x: -x[1])
    return rescored[:k]


def predict(mms: MMS, retriever: Retriever, text: str) -> list[str]:
    codes = [c for c, _ in rank(mms, retriever, text, k=3)]
    return codes or list(FALLBACK)
