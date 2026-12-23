# Daktari

Paste or upload a clinic note and get ICD-11 codes, with the WHO wording each one matched.
*Daktari* is Swahili for doctor.

It reads SOAP notes, shorthand and scribe transcripts, in English and in several other languages.
It runs with a free AI model when one is available, and on its own search engine when not.

> For learning and drafting. A trained coder must check every code before it is used.

## Accuracy

Without AI, measured with `python scripts/evaluate.py`:

| Notes | First code right | Right code in top 3 |
|---|---|---|
| Clinic notes, 60, English | 75% (was 50%) | 92% (was 72%) |
| Synthetic v1, 114, 8 languages | 60% (was 37%) | 75% (was 50%) |
| **Synthetic v2, 125, 8 languages, held out** | **57%** (was 34%) | **72%** (was 46%) |

"Was" is the first version of the search engine. The first two sets were used for tuning, so
v2 is the fair number. It covers every chapter of ICD-11 and is harder than everyday clinic work.

With AI: **not measured yet** for this model. Run `python scripts/evaluate.py --ai dev --limit 40`
with a key; the free limits make it slow.

## How it works

1. **Search.** Every WHO title, index term and inclusion (763,000 of them, in 8 languages) is
   scored on how much of the note it catches and how much of the *term* is covered. A plain
   "gastritis" therefore beats "chronic atrophic gastritis" when the note says no more.
   The stated diagnosis counts most, treatment counts least, and negated findings are dropped.
   A small embedding model (IBM Granite, running on the same server) then adds a score for
   *meaning*, which catches conditions described in other words.
2. **AI, one call.** Qwen 3.8 27B on Groq gets the note and 32 candidates and can only pick from
   that list. It asks for a second search only when nothing fits.
3. **Check.** The page says, in plain words, whether both methods gave the same answer. A quote is shown only if it is really
   in the note.

If the AI is slow, wrong, out of quota or switched off, the search answer is returned.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m uvicorn app:app --reload     # http://localhost:8000
.venv/bin/python -m pytest -q
.venv/bin/python -m daktari notes.jsonl codes.jsonl   # a whole file; add --ai to use Groq
```

For AI, copy `.env.example` to `.env` and paste your key after `GROQ_API_KEY=`. Git ignores `.env`.

## Deploy on Vercel

1. Import this repository. No build settings are needed.
2. Add `GROQ_API_KEY` under Environment Variables. Use a key on Groq's **free** plan.
3. Recommended: add an Upstash Redis store from the Vercel Marketplace, so limits are shared by
   all server instances, and set `IP_SALT` to a long random string.
4. Recommended: under Firewall, add a rate-limit rule for paths starting with `/api/`.

## Limits and privacy

- Per visitor: 20 requests a minute, 2 AI notes a minute, 10 AI notes a day. For everyone
  together: 95 AI requests a day. After that, answers come from search.
- Without Redis these counts are kept per server instance, so they are approximate.
- The embedding model runs on this server, so it sends nothing anywhere. `SEMANTIC=0` turns it off.
- Notes are handled in memory and not saved or logged by this code. With AI on, the note goes to
  Groq in the US. Labelled names, phone numbers, emails and ID numbers are removed first, but
  names in running text are not caught. Do not submit identifiable patient data.
- Scans and photos are not read; the file must contain text.

## What is in here

| Path | |
|---|---|
| `app.py`, `web/` | API and page |
| `daktari/` | search, AI step, quotas, redaction, file reading |
| `data/who/`, `data/mms-2026-01.json` | WHO ICD-11 data ([NOTICE.md](NOTICE.md)) |
| `data/index.npz`, `data/semantic.npz` | built from the above by `python -m daktari.index` and `python -m daktari.semantic` |
| `data/model/` | embedding model, 123 MB ([NOTICE.md](NOTICE.md)) |
| `data/notes/` | labelled test notes |
| `scripts/` | evaluation, tuning, and how the data was made |

Known gaps: Hindi and Swahili have no WHO translation here, so they rely on a small glossary and
English loanwords. The Swahili glossary has not been checked by a clinician who speaks it.
The reasons behind each choice are in [DECISIONS.md](DECISIONS.md).
