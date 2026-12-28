# Daktari

Paste or upload a clinic note and get ICD-11 codes, with the WHO wording each one matched.
*Daktari* is Swahili for doctor.

It reads SOAP notes, shorthand and scribe transcripts, in English and in several other languages.
It runs with a free AI model when one is available, and on its own search engine when not.

> For learning and drafting. A trained coder must check every code before it is used.

## Accuracy

Without AI, measured with `python scripts/evaluate.py`:

| Notes | First code right (likely range) | Right code in top 3 |
|---|---|---|
| Clinic notes, 60, English | 72% (59% to 81%) | 92% |
| Synthetic v1, 114, 8 languages | 61% (52% to 70%) | 77% |
| Synthetic v2, 125, 8 languages, held out | 58% (50% to 67%) | 74% |
| **Fresh, 72, 8 languages, written last and never tuned on** | **39%** (28% to 50%) | **58%** |
| Text with no illness in it, 60 | 95% correctly get no code | |

The range is the 95% margin of error: on 125 notes, "58%" cannot be told apart from 50% or 67%.
**Fresh is the fairest number.** It was written on 28 December 2026 by a model that had not seen this
project, for randomly drawn codes, and it is hard on purpose: rare conditions, two notes in three
not in English. Everyday clinic notes are nearer the first row.

### It knows when it is guessing

The page says how sure the search is. On the 197 notes it was not fitted on (v2 and fresh):

| The page says | How often | Exact code right |
|---|---|---|
| Likely right | 31% of notes | 84% (52 of 62) |
| Check the exact type | 23% | 51% (23 of 45), right condition 80% |
| Compare before using | 15% | 41% (12 of 29) |
| Only a guess | 31% | 23% (14 of 61) |

GitHub reruns the tests and these numbers on every push (`.github/workflows/checks.yml`) and
shows a red cross if a set loses more than two right answers.

### With AI

**Not measured yet.** `python scripts/measure_ai.py` does it with your own key. It stops at Groq's
daily limit and goes on where it stopped the next day, or takes minutes on a paid plan. It also
shows how often "Both methods agree" is right. Add `--model openai/gpt-oss-120b` to compare models.

## How it works

1. **Search.** Every WHO title, index term and inclusion (763,000 of them, in 8 languages) is
   scored on how much of the note it catches and how much of the *term* is covered. A plain
   "gastritis" therefore beats "chronic atrophic gastritis" when the note says no more.
   The stated diagnosis counts most, treatment counts least, and denied findings are dropped
   ("no fever, cough or rash", "malaria ruled out", "Any cough? No."), in the languages above.
   A small embedding model (IBM Granite, running on the same server) then adds a score for
   *meaning*, which catches conditions described in other words. If nothing in the text comes
   close to any WHO term, there is no code.
2. **AI, one call.** Qwen 3.8 27B on Groq gets the note and 32 candidates and can only pick from
   that list. It asks for a second search only when nothing fits.
3. **Check.** The page says, in plain words, whether both methods gave the same answer. A quote is shown only if it is really
   in the note.

If the AI is slow, out of quota or switched off, the search answer is returned. If the AI says that
nothing fits, the page says so.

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
  Groq in the US. Labelled and titled names, names next to an age, phone numbers, emails, addresses, birth dates
  and ID numbers are removed first. "See what the AI would receive" shows the result. A name in
  running text can still be missed, so do not submit identifiable patient data.
- Notes over 5,000 characters are shortened for the AI: the start, the end and the stated
  diagnosis. The page says when that happened.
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
