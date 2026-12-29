"""Score the AI step with your own Groq key. The key stays on your computer.

    python scripts/measure_ai.py                                # all sets, the model in .env
    python scripts/measure_ai.py fresh --model openai/gpt-oss-120b
    python scripts/measure_ai.py --report                       # only print the numbers so far

It stops when Groq's limit is reached and goes on where it stopped when you run it again, so on
the free plan you run the same line once a day until it says it is done. Results go to
results/ai-conditions-MODEL.jsonl: note ids, codes, tokens and seconds, never the text of a note.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate import interval, load  # noqa: E402

from daktari import offline  # noqa: E402
from daktari.llm import AIUnavailable, GroqCoder, NothingFits, Unreadable  # noqa: E402
from daktari.redact import redact  # noqa: E402
from daktari.service import category  # noqa: E402

SETS = ["multi-held", "fresh", "synth_v2", "dev", "synth_v1_audited", "no_condition", "multi-tune"]


def measure(ai: GroqCoder, rows: list[dict], name: str, out: Path, pause: float, log=print) -> bool:
    """True when every row has a result. An unreadable answer is a wrong answer, so it is kept.
    Only a limit, a bad key or a lost connection stops the run, and those rows are tried again."""
    done = {(r["set"], r["id"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    for x in rows:
        if (name, x["id"]) in done:
            continue
        search = offline.conditions(ai.mms, ai.r, x["text"])
        base, sure = (search[0]["codes"], search[0]["level"]) if search else ([], "none")
        used, t, error, found = ai.tokens, time.monotonic(), None, [{}]
        try:
            found = ai.code(redact(x["text"]))["conditions"]
        except NothingFits:
            error = "nothing fits"
        except Unreadable as e:
            error = e.reason
        except AIUnavailable as e:
            log(f"Stopped at {name} {x['id']}: {e.reason} Run the same line again later.")
            return False
        row = {"set": name, "id": x["id"], "codes": found[0].get("codes", []), "search": base, "sure": sure,
               "all": [c["codes"][0] for c in found if c], "search_all": [c["codes"][0] for c in search],
               "quoted": bool(found[0].get("evidence") or any(c["words"] for c in search if c["codes"][:1] == found[0].get("codes", [])[:1])), "error": error, "tokens": ai.tokens - used,
               "seconds": round(time.monotonic() - t, 2)}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        time.sleep(pause)
    return True


def label(r: dict) -> str:
    """The same wording as the page: did the AI and the search agree on the AI's main condition?"""
    ai, search = r["codes"][:1], r["search_all"]
    if not ai:
        return "AI gave no code"
    if ai[0] in search:
        return "both agree" if r["quoted"] else "both agree, no quote"
    return "same condition, other type" if category(ai[0]) in map(category, search) else "they differ"


def report(results: list[dict], sets: dict[str, list[dict]]) -> str:
    gold = {(n, x["id"]): set(x["gold"]) for n, rows in sets.items() for x in rows}
    lines, results = [], [r for r in results if (r["set"], r["id"]) in gold]

    def right(r: dict, key: str) -> bool:
        g = gold[r["set"], r["id"]]
        return r[key][0] in g if g and r[key] else not g and not r[key]

    def show(title: str, rs: list[dict], key: str = "codes") -> None:
        k, n = sum(right(r, key) for r in rs), len(rs)
        if n:
            lo, hi = interval(k, n)
            lines.append(f"{title:44s} {k} of {n} right  {k / n:.0%} ({lo:.0%} to {hi:.0%})")

    for name in sets:
        rs = [r for r in results if r["set"] == name]
        if rs and name.startswith("multi"):
            for who, key in (("AI", "all"), ("search on the same notes", "search_all")):
                ok = sum(len(gold[name, r["id"]] & set(r[key])) for r in rs)
                want, said = sum(len(gold[name, r["id"]]) for r in rs), sum(len(set(r[key])) for r in rs)
                lines.append(f"{f'{name}: {who}':44s} found {ok} of {want} conditions, {ok} of its {said} codes right")
            continue
        show(f"{name}: AI", rs)
        show(f"{name}: search on the same notes", rs, "search")
    real = [r for r in results if gold[r["set"], r["id"]] and not r["set"].startswith("multi")]
    for name in sorted({label(r) for r in real}):
        show(f"when {name}", [r for r in real if label(r) == name])
    if results:
        s = sorted(r["seconds"] for r in results)
        lines.append(f"tokens per note {sum(r['tokens'] for r in results) / len(results):.0f}, "
                     f"seconds: half under {s[len(s) // 2]}, 95% under {s[int(len(s) * .95)]}")
    return "\n".join(lines)


def main() -> None:
    from daktari import llm
    from daktari.mms import MMS
    from daktari.retrieve import Retriever
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", default=SETS)
    ap.add_argument("--model", default=llm.MODEL)
    ap.add_argument("--limit", type=int, help="only the first N notes of each set")
    ap.add_argument("--pause", type=float, default=15, help="seconds between notes; 0 on a paid plan")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / f"ai-conditions-{a.model.replace('/', '-')}.jsonl"
    sets = {n: load(n)[:a.limit] for n in a.sets}
    if not a.report:
        out.parent.mkdir(exist_ok=True)
        mms = MMS()
        ai = GroqCoder(mms, Retriever(mms), model=a.model)
        if not ai.key:
            sys.exit("Put your key in .env first: GROQ_API_KEY=...")
        done = all(measure(ai, rows, n, out, a.pause) for n, rows in sets.items())
        print("All notes are done.\n" if done else "")
    if out.exists():
        print(report([json.loads(x) for x in out.read_text().splitlines()], sets))


if __name__ == "__main__":
    main()
