"""Accuracy on the labelled notes.

    python scripts/evaluate.py                    # no-AI engine, every set
    python scripts/evaluate.py --check            # fail if accuracy fell (what GitHub runs)
    python scripts/evaluate.py --save             # accept the current numbers as the new baseline

multi holds notes with 2 to 4 conditions. For it, "found" is how many of the conditions got their
right code, and "correct" is how many of the codes given are right. The rules were tuned on
multi-tune; multi-held was only scored, so that is the number to quote.

The range is the 95% margin of error: with 125 notes, 57% right means "between 48% and 65%".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SETS = ["dev", "synth_v1_audited", "synth_v2", "fresh", "no_condition", "multi-tune", "multi-held"]
BASELINE = ROOT / "data" / "notes" / "baseline.json"
_engine = {}


def interval(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval: the usual margin of error, but honest for small sets."""
    if not n:
        return 0.0, 0.0
    p, d = right / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def score(rows: list[dict], out: list[dict]) -> dict:
    """first: the first code is right. listed: a right code is among the ones offered to the AI.
    sure: the page says "Likely right". For text with no condition, no code is the right answer."""
    s = dict(notes=len(rows), first=0, top3=0, listed=0, no_code=0, sure=0, sure_right=0, right=0, said=0, gold=0)
    for x, o in zip(rows, out):
        gold, codes = set(x["gold"]), o["codes"]
        s["no_code"] += not codes
        s["right"] += len(gold & set(o["all"]))
        s["said"] += len(set(o["all"]))
        s["gold"] += len(gold)
        if not gold:
            s["first"] += not codes
            s["top3"] += not codes
            continue
        s["first"] += bool(codes) and codes[0] in gold
        if o.get("level") == "high":
            s["sure"] += 1
            s["sure_right"] += codes[0] in gold
        s["top3"] += bool(gold & set(codes[:3]))
        # In multi every label is a condition of its own; elsewhere two labels mean "either is right".
        s["listed"] += gold <= set(o["list"]) if "part" in x else bool(gold & set(o["list"]))
    return s


def dropped(now: dict, base: dict, slack: int = 2) -> list[str]:
    """Sets that lost more than `slack` right answers. The 8-bit model gives slightly different
    numbers on different processors, so one or two notes can move without any change in the code."""
    return [f"{name}: {k} {b[k]} -> {now[name][k]}" for name, b in base.items() if name in now
            for k in ("first", "top3", "right") if k in b and now[name][k] < b[k] - slack]


def load(name: str) -> list[dict]:
    """"multi-held" is the held half of multi.jsonl."""
    file, _, part = name.partition("-")
    rows = [json.loads(x) for x in open(ROOT / f"data/notes/{file}.jsonl", encoding="utf-8")]
    return [x for x in rows if x["part"] == part] if part else rows


def _start(threads: int) -> None:
    from daktari import semantic
    init = semantic.Encoder.__init__
    semantic.Encoder.__init__ = lambda self, _=None: init(self, threads)
    from daktari.mms import MMS
    from daktari.retrieve import Retriever
    _engine["mms"] = MMS()
    r = _engine["r"] = Retriever(_engine["mms"])
    if r.semantic:  # the answer and the AI list read the same note: embed it once
        r.semantic.scores = lru_cache(maxsize=2)(r.semantic.scores)


def _search(text: str) -> dict:
    from daktari import offline
    from daktari.llm import candidates
    m, r = _engine["mms"], _engine["r"]
    found = offline.conditions(m, r, text)
    main = found[0] if found else {"codes": [], "level": "none"}
    return {"codes": main["codes"], "level": main["level"], "all": [x["codes"][0] for x in found], "list": candidates(m, r, text)}


def line(name: str, lang: str, s: dict) -> str:
    n = s["notes"]
    if name.startswith("multi"):
        (a, b), (c, d) = interval(s["right"], s["gold"]), interval(s["right"], s["said"])
        return (f"{name:17s} {lang:11s} n={n:3d}  found {s['right']}/{s['gold']} {s['right'] / s['gold']:4.0%} ({a:.0%} to {b:.0%})"
                f"  correct {s['right']}/{s['said']} {s['right'] / max(1, s['said']):4.0%} ({c:.0%} to {d:.0%})"
                f"  main condition right {s['first'] / n:4.0%}  all on AI list {s['listed'] / n:4.0%}")
    lo, hi = interval(s["first"], n)
    return (f"{name:17s} {lang:11s} n={n:3d}  first {s['first'] / n:4.0%} ({lo:.0%} to {hi:.0%})  top-3 {s['top3'] / n:4.0%}"
            f"  on AI list {s['listed'] / n:4.0%}  no code {s['no_code']:2d}  sure and right {s['sure_right']}/{s['sure']}"
            f"  codes per note {s['said'] / n:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=SETS)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--languages", action="store_true", help="also show each language")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    now = {}
    with ProcessPoolExecutor(a.jobs, initializer=_start, initargs=(max(1, (os.cpu_count() or 1) // a.jobs),)) as ex:
        for name in a.sets:
            rows = load(name)
            out = list(ex.map(_search, [x["text"] for x in rows], chunksize=2))
            now[name] = score(rows, out)
            print(line(name, "all", now[name]), flush=True)
            for lang in sorted({x.get("lang", "English") for x in rows}) if a.languages else []:
                pick = [i for i, x in enumerate(rows) if x.get("lang", "English") == lang]
                print(line(name, lang, score([rows[i] for i in pick], [out[i] for i in pick])))
    if a.save:
        BASELINE.write_text(json.dumps(now, indent=1) + "\n")
    if a.check:
        bad = dropped(now, json.loads(BASELINE.read_text()))
        sys.exit("Accuracy fell:\n  " + "\n  ".join(bad) if bad else "Accuracy held." and 0)


if __name__ == "__main__":
    main()
