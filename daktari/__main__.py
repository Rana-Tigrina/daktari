"""Code a file of notes: python -m daktari IN.jsonl OUT.jsonl [--ai]
Input lines are {"id", "text"}; output lines are {"id", "codes"}, best first. No condition in the text gives an empty list."""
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
        codes = [c["code"] for c in svc.code(str(row.get("text") or ""), "--ai" in sys.argv)["codes"]]
        out.write(json.dumps({"id": row["id"], "codes": codes}) + "\n")
        out.flush()
