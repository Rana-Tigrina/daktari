"""Build a synthetic test set covering every ICD-11 chapter and several languages.

Why: the dev set is 60 English notes from about 10 chapters. Tuning on it alone would overfit.

How: sample leaf codes stratified across chapters 01-25 (and include some `.Z`
unspecified codes), then ask Claude Sonnet to write a realistic outpatient note in a given style and language that supports *exactly*
that code, without copying the ICD title wording. Gold = the sampled code.

Known limits: labels are only as good as the generator; one model
writes every note (style bias); the generator may make the note fit a sibling code.
Usage: python scripts/make_synth.py N OUT.jsonl [seed]
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from daktari.mms import MMS  # noqa: E402

GEN_MODEL = "claude-sonnet-5-5"
STYLES = {
    "typed_consult": "a typed SOAP-style consult note (S:/O:/A:/P:) with abbreviations, 80-150 words",
    "short_consult": "a terse 1-3 line consult note in clinician shorthand, 25-60 words",
    "ambient_transcript": "an ambient-scribe transcript of the doctor-patient conversation "
                          "(Doctor:/Patient: turns), 120-220 words, the diagnosis said aloud by the doctor",
}
LANGS = ["English"] * 5 + ["French", "Spanish", "Portuguese", "Arabic", "Swahili", "Hindi", "German"]

PROMPT = """You write realistic synthetic outpatient clinical notes for testing a medical coding system.

Target ICD-11 MMS code: {code} — "{title}"
Hierarchy: {path}

Write {style}. Language: {lang}.
Rules:
- The note must clearly support exactly this code as the main reason for the visit, with the level of detail the code implies ({detail}).
- Write the way a real clinician in a busy outpatient clinic would: symptoms, findings, maybe a test, a stated assessment and a plan. Use everyday clinical terms, synonyms or abbreviations rather than copying the ICD title verbatim.
- Do not mention any ICD code. No patient names.
Return only the note text."""


def detail_hint(mms, code):
    if code.endswith("Z"):
        return "an unspecified code: do NOT give the extra detail (type, site, organism, severity) that would select a more specific sibling"
    return "include the specific detail that distinguishes it from its siblings"


def sample_codes(mms, n, rng):
    by_ch = {}
    for c, r in mms.by_code.items():
        if not r["leaf"] or r["chapter"] in ("26",) or (r["residual"] and c.endswith("Y")):
            continue
        # v2 sampler: skip codes that are never a single primary code
        if r["chapter"] == "23" or "emergency code" in r["title"].lower() or c.startswith("MG50"):
            continue
        by_ch.setdefault(r["chapter"], []).append(c)
    chapters = sorted(by_ch)
    picks = []
    while len(picks) < n:
        for ch in chapters:
            if len(picks) >= n:
                break
            picks.append(rng.choice(by_ch[ch]))
    rng.shuffle(picks)
    return picks


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    tag = os.path.basename(out).split(".")[0]
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 11)
    mms = MMS()
    client = anthropic.Anthropic(max_retries=4)
    jobs = []
    for i, code in enumerate(sample_codes(mms, n, rng)):
        style = rng.choice(list(STYLES))
        lang = rng.choice(LANGS)
        path = " > ".join(mms.title(a) for a in reversed(mms.ancestors(code)))
        jobs.append((i, code, style, lang, path))

    def gen(job):
        i, code, style, lang, path = job
        resp = client.messages.create(
            model=GEN_MODEL, max_tokens=2000, output_config={"effort": "low"},
            messages=[{"role": "user", "content": PROMPT.format(
                code=code, title=mms.title(code), path=path or "(top level)",
                style=STYLES[style], lang=lang, detail=detail_hint(mms, code))}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return {"id": f"{tag}-{i:03d}", "text": text, "gold": [code], "style": style,
                "lang": lang, "chapter": mms.by_code[code]["chapter"], "slice": "B"}

    with ThreadPoolExecutor(8) as ex, open(out, "w", encoding="utf-8") as f:
        for row in ex.map(gen, jobs):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(row["id"], row["gold"], row["lang"], row["style"], file=sys.stderr)


if __name__ == "__main__":
    main()
