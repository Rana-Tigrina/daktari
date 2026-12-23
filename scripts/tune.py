"""Grid search for the no-AI engine on the *tuning* sets only (dev + synthetic v1).
synth_v2 is never read here: it is the held-out check."""
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from daktari import offline
from daktari.mms import MMS
import os as _os; _os.environ["SEMANTIC"] = "0"  # tunes the word search alone
from daktari.retrieve import Params, Retriever

SETS = {n: [json.loads(l) for l in open(ROOT / f"data/notes/{n}.jsonl")] for n in ("dev", "synth_v1_audited")}
M = R = None

def init():
    global M, R
    M = MMS(); R = Retriever(M)

def run(kw):
    R.p = Params(**kw)
    res = []
    for rows in SETS.values():
        t1 = t3 = t40 = 0
        for x in rows:
            g = set(x["gold"]); p = [c for c, _ in offline.rank(M, R, x["text"], 40)]
            t1 += p[0] in g; t3 += bool(g & set(p[:3])); t40 += bool(g & set(p))
        n = len(rows); res.append((t1 / n, t3 / n, t40 / n))
    score = sum((2 * a + b) / 3 for a, b, _ in res) / 2
    return score, kw, res

if __name__ == "__main__":
    names = ("dx", "phrase", "cover", "title")
    grid = [dict(zip(names, v)) for v in itertools.product(
        (2, 3, 5), (2, 4, 8), (0.75, 1, 1.4), (1.0, 1.1))]
    with ProcessPoolExecutor(max(1, int(os.environ.get('JOBS', (os.cpu_count() or 4) - 2))), initializer=init) as ex:
        out = sorted(ex.map(run, grid), key=lambda x: -x[0])
    for s, kw, res in out[:8] + out[-1:]:
        print(f"{s:.3f}", kw, "  ".join("/".join(f"{v:.2f}" for v in r) for r in res))
