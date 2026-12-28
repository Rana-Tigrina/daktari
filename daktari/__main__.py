"""Code a file of notes: python -m daktari IN.jsonl OUT.jsonl [--ai]
Input lines are {"id", "text"}. Output lines are {"id", "codes", "conditions"}: the main condition's
codes, best first, then the same for every condition. No condition in the text gives empty lists."""
import json
import sys

from .service import Service

args = [a for a in sys.argv[1:] if a != "--ai"]
if len(args) != 2:
    sys.exit(__doc__)
svc = Service()
with open(args[0], encoding="utf-8-sig") as f, open(args[1], "w", encoding="utf-8") as out:
    for line in filter(str.strip, f):
        row = json.loads(line)
        r = svc.code(str(row.get("text") or ""), "--ai" in sys.argv)
        each = [[c["code"] for c in x["codes"]] for x in r["conditions"]]
        out.write(json.dumps({"id": row["id"], "codes": each[0] if each else [], "conditions": each}) + "\n")
        out.flush()
