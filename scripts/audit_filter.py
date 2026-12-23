"""Drop synthetic notes whose gold code is not a plausible *single primary* code, by a rule
stated in the exclusion rule below: chapter 23 (external causes: supplementary to an injury code),
'emergency code' placeholders in chapter 25, and MG50 antimicrobial-resistance supplements.
Usage: audit_filter.py IN.jsonl OUT.jsonl"""
import json, sys
sys.path.insert(0, ".")  # run from the project root
from daktari.mms import MMS


def excluded(m, code):
    r = m.by_code[code]
    return (r["chapter"] == "23" or "emergency code" in r["title"].lower() or code.startswith("MG50"))


if __name__ == "__main__":
    m = MMS()
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    keep = [r for r in rows if not excluded(m, r["gold"][0])]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(keep)}/{len(rows)}")
