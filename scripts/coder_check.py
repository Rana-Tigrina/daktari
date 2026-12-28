"""Have a trained coder check the test labels, without seeing them first.

    python scripts/coder_check.py make                       # writes results/coder-check.csv, 50 notes
    python scripts/coder_check.py score results/coder-check.csv

The coder fills in the "codes" column in any spreadsheet program: every ICD-11 code the visit needs,
separated by spaces. The labels are left out on purpose, so that nobody is led to an answer.
The labels were written by an AI model, so until a person has done this they are not proven.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load  # noqa: E402

FILE = ROOT / "results" / "coder-check.csv"


def picked() -> list[dict]:
    """The 32 unseen notes with several conditions, and every fourth fresh note."""
    return load("multi-held") + load("fresh")[::4]


def make(path: Path = FILE) -> None:
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # the BOM lets Excel show Hindi and Arabic
        w = csv.writer(f)
        w.writerow(["id", "note", "codes", "comment"])
        w.writerows([x["id"], x["text"], "", ""] for x in picked())


def score(path: Path) -> str:
    gold = {x["id"]: set(x["gold"]) for x in picked()}
    with open(path, newline="", encoding="utf-8-sig") as f:
        done = {r["id"]: set(re.findall(r"[0-9A-Z]{4}(?:\.[0-9A-Z]{1,2})?", r["codes"].upper())) for r in csv.DictReader(f)}
    done = {i: codes for i, codes in done.items() if codes and i in gold}
    same = sum(len(codes & gold[i]) for i, codes in done.items())
    labels, coder = sum(len(gold[i]) for i in done), sum(map(len, done.values()))
    lines = [f"{len(done)} notes checked. The coder agrees with {same} of our {labels} labels and gave {coder} codes."]
    lines += [f"{i}: ours {' '.join(sorted(gold[i] - c)) or '-'}  coder {' '.join(sorted(c - gold[i])) or '-'}"
              for i, c in done.items() if c != gold[i]]
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:] == ["make"]:
        make()
        print(f"Send this file to the coder: {FILE}")
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        print(score(Path(sys.argv[2])))
    else:
        sys.exit(__doc__)
