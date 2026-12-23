"""Harvest ICD-11 MMS 2026-01 index terms, inclusions, exclusions and short definitions
from a *local* WHO ICD-API container (whoicd/icd-api, licence accepted by the user).

Run once at development time; the output ships in the repo. Then run `python -m daktari.index`.

  docker run -d -p 8382:80 -e acceptLicense=true -e saveAnalytics=false \
      -e include=2026-01_en whoicd/icd-api
  python scripts/harvest_who.py en data/who/en.json.gz

Data: WHO ICD-11, CC BY-ND 3.0 IGO. We store the labels unchanged (no adaptation).
"""
import gzip
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from daktari.mms import MMS  # noqa: E402

BASE = "http://localhost:8382"


def labels(items):
    out = []
    for it in items or []:
        lab = (it.get("label") or {}).get("@value")
        if lab and lab not in out:
            out.append(lab)
    return out


def fetch(uri: str, lang: str) -> dict:
    url = BASE + uri.replace("http://id.who.int", "").replace("/release/11/mms/", "/release/11/2026-01/mms/")
    req = urllib.request.Request(url, headers={
        "API-Version": "v2", "Accept-Language": lang, "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
    return {}


def main():
    lang, out = sys.argv[1], sys.argv[2]
    mms = MMS()
    items = [(c, r["uri"]) for c, r in mms.by_code.items()]

    def one(item):
        code, uri = item
        try:
            d = fetch(uri, lang)
        except Exception as e:
            return code, {"error": repr(e)}
        defin = ((d.get("definition") or {}).get("@value") or "")
        first = re.split(r"(?<=[.;])\s", defin, maxsplit=1)[0][:200]
        return code, {
            "uri": uri,
            "title": (d.get("title") or {}).get("@value", ""),
            "terms": labels(d.get("indexTerm")),
            "incl": labels(d.get("inclusion")),
            "excl": labels(d.get("exclusion")),
            "def": first,
        }

    result, errors = {}, 0
    with ThreadPoolExecutor(16) as ex:
        for i, (code, rec) in enumerate(ex.map(one, items), 1):
            if "error" in rec:
                errors += 1
            else:
                result[code] = rec
            if i % 2000 == 0:
                print(f"{i}/{len(items)} errors={errors}", file=sys.stderr, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    print(f"wrote {len(result)} codes, {errors} errors -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
