"""No-key prediction: retriever ranking plus coding priors.

Priors are structural ICD-11 coding conventions, not fitted to dev notes:
- `.Y` "Other specified X" is for a detail that is stated but has no code of its own. In a
  note it is almost never the best guess when a named or unspecified sibling exists.
- Chapter 26 (traditional medicine, TM2) codes are dual-coding add-ons used only in TM practice.
- Chapter 23 (external causes) says how an injury happened, and is added to the injury's own code.
- Chapter 21 symptom codes are right only when no diagnosis is made, so they get a mild penalty.
"""
from __future__ import annotations

import math
from functools import lru_cache

from .conditions import Finder, about_today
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


def rank(mms: MMS, retriever: Retriever, text: str, k: int = 50, hits: list | None = None) -> list[tuple[str, float]]:
    """The best codes whatever the text says: the candidate list for the AI. `hits`: from look()."""
    return _rescore(mms, retriever.search(text, k=300) if hits is None else hits, k)


# How sure is the search? The lead of the first code over the second and third says it best: of
# eleven signals tried on dev and synth_v1, adding the others to these two did not help.
# Weights come from scripts/fit_confidence.py. README.md says how often each level was right on
# notes never used for fitting (synth_v2 and fresh).
SURE = (-1.874, 2.843, 5.534)
HIGH, MEDIUM = 0.8, 0.5


def leads(hits: list[tuple[str, float]]) -> tuple[float, float]:
    s = [v for _, v in hits[:3]] + [0.0] * 3
    return s[0] - s[1], s[0] - s[2]


def level(hits: list[tuple[str, float]]) -> str:
    a, b = leads(hits)
    p = 1 / (1 + math.exp(-(SURE[0] + SURE[1] * a + SURE[2] * b)))
    if p >= HIGH:
        return "high"
    if len(hits) > 1 and hits[0][0].split(".")[0] == hits[1][0].split(".")[0]:
        return "type"  # the first two are the same condition: only the exact type is open
    return "medium" if p >= MEDIUM else "low"


def answer(mms: MMS, retriever: Retriever, text: str, k: int = 3, looked: tuple | None = None) -> tuple[list[str], str]:
    """The no-AI answer and how sure it is. No codes when the text holds no condition."""
    hits, found = looked or retriever.look(text, k=300)
    best = _rescore(mms, hits, max(k, 3))
    return ([c for c, _ in best[:k]], level(best)) if found and best else ([], "none")


def predict(mms: MMS, retriever: Retriever, text: str, k: int = 3) -> list[str]:
    return answer(mms, retriever, text, k)[0]


MAX_CONDITIONS = 8


def conditions(mms: MMS, retriever: Retriever, text: str, looked: tuple | None = None) -> list[dict]:
    """Every condition in the note, the main one first: its codes (best first), how sure, and the
    note's own words for it. The whole-note search answers for one, the named ones are the rest."""
    find = finder(mms, retriever)
    named, seen = [], set()
    for a in sorted(find(text), key=lambda a: not a.stated):    # stated first, else in the note's order
        a.words = find.words(a, text)
        if a.words.lower() not in seen:                         # one card for one phrase
            named.append(a)
        seen.update({a.words.lower()} - {""})
    stated = [a for a in named if a.stated]
    today = about_today(text, bool(stated))
    codes, sure = answer(mms, retriever, today, looked=looked if today == text else None)
    if not codes and not stated:
        return []
    if not codes:                           # too short for the whole-note search: "A: Gout."
        codes, sure = [stated[0].code, *stated[0].others], "named"
    several = len(stated) > 1
    block, wide = codes[0][:3], codes[0][3:] == "Z"   # AB0Z: "unspecified" for all of AB0, so AB00 beside it says more
    near = (next((a for a in named if a.code == codes[0]), None)
            or next((a for a in named if a.code.split(".")[0] == codes[0].split(".")[0]
                     or wide and a.stated and a.code[:3] == block), None))
    main = {"codes": codes, "level": sure, "words": near.words if near else ""}
    if near and near.code != codes[0] and (several or wide):
        main["codes"] = [near.code, *codes]
        if near.stated:
            main["level"] = "named"
    if near and several and near.stated and sure != "high":
        main["level"] = "named"
    if not near and several:
        main = None                         # a list of conditions pulls the whole-note search in every direction
    elif not near and stated and not several:
        near = stated[0]                    # one diagnosis, read in two ways: the second is the first alternative
        main["codes"] = [codes[0], near.code, *codes[1:]]
    out = []
    for a in named:
        if a is near:
            out.append(main)
            continue
        others = [a.code, *a.others]
        if len(others) < 3:
            others += [c for c, _ in _rescore(mms, retriever.search_terms([a.clause], 20), 8)]
        out.append({"codes": others, "level": "named" if a.stated else "mentioned", "words": a.words})
    # With several, the note's own list says which comes first, unless the search is sure.
    if main and not (several and near and near.stated and sure != "high"):
        out = [main] + [x for x in out if x is not main]
    for x in out:
        x["codes"] = list(dict.fromkeys(x["codes"]))[:3]
    return out[:MAX_CONDITIONS]


@lru_cache(maxsize=1)
def finder(mms: MMS, retriever: Retriever) -> Finder:
    return Finder(mms, retriever)
