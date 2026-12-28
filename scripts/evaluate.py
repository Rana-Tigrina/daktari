"""Accuracy of either engine on a labelled set, overall and per language.

    python scripts/evaluate.py                       # no-AI engine, all sets
    python scripts/evaluate.py --ai dev --limit 40   # Groq; needs GROQ_API_KEY and patience
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from daktari import offline  # noqa: E402
from daktari.llm import AIUnavailable, GroqCoder  # noqa: E402
from daktari.mms import MMS  # noqa: E402
from daktari.redact import redact  # noqa: E402
from daktari.retrieve import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sets", nargs="*", default=["dev", "synth_v1_audited", "synth_v2"])
ap.add_argument("--ai", action="store_true")
ap.add_argument("--limit", type=int)
ap.add_argument("--pause", type=float, default=25, help="seconds between AI notes (free tier)")
a = ap.parse_args()
mms = MMS()
r = Retriever(mms)
ai = GroqCoder(mms, r) if a.ai else None
if ai and not ai.key:
    sys.exit("Set GROQ_API_KEY first.")
for name in a.sets:
    rows = [json.loads(x) for x in open(ROOT / f"data/notes/{name}.jsonl", encoding="utf-8")][:a.limit]
    by, failed, agree = defaultdict(lambda: [0, 0, 0]), 0, [0, 0]
    for x in rows:
        gold = set(x["gold"])
        base = offline.predict(mms, r, x["text"])
        codes = base
        if ai:
            try:
                codes = ai.code(redact(x["text"]))["codes"]
            except AIUnavailable as e:
                failed += 1
                print(x["id"], e.reason, file=sys.stderr)
            else:
                if codes[:1] == base[:1]:
                    agree[0] += 1
                    agree[1] += codes[0] in gold
            time.sleep(a.pause)
        for k in ("all", x.get("lang", "English")):
            by[k][0] += 1
            by[k][1] += bool(codes) and codes[0] in gold
            by[k][2] += bool(gold & set(codes[:3]))
    for lang, (n, t1, t3) in sorted(by.items(), key=lambda v: -v[1][0]):
        print(f"{name:17s} {lang:11s} n={n:3d}  top-1 {t1 / n:.3f}  top-3 {t3 / n:.3f}")
    if ai:
        print(f"{name}: {failed} notes fell back to no-AI; engines agreed on {agree[0]}, right on {agree[1]}")
