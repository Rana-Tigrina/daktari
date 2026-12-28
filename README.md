# Daktari

Paste or upload a clinic note and get an ICD-11 code for every condition in it, with the words in
the note that each code came from.
*Daktari* is Swahili for doctor.

It reads SOAP notes, shorthand and scribe transcripts, in English and in several other languages.
It runs with a free AI model when one is available, and on its own search engine when not.

> For learning and drafting. A trained coder must check every code before it is used.

## Accuracy

Without AI, measured with `python scripts/evaluate.py`:

**Notes with 2 to 4 conditions** (64 notes, 182 conditions, common outpatient problems, 8 languages):

| Notes | Conditions found, with the right code | Codes given that are right |
|---|---|---|
| Practice half, 32: the rules were written with these | 85% (77 of 91) | 91% (77 of 85) |
| **Unseen half, 32: only scored** | **71%** (65 of 91, likely 61% to 80%) | **75%** (65 of 87, likely 65% to 83%) |

Before this, the app gave one main code, which found 24% of the conditions in the unseen half.

**Notes labelled with one condition:**

| Notes | First code right (likely range) | Right code in top 3 |
|---|---|---|
| Clinic notes, 60, English | 75% (63% to 84%) | 93% |
| Synthetic v1, 114, 8 languages | 58% (49% to 67%) | 75% |
| Synthetic v2, 125, 8 languages, held out | 56% (47% to 64%) | 72% |
| **Fresh, 72, 8 languages, written last and never tuned on** | **38%** (27% to 49%) | **57%** |
| Text with no illness in it, 60 | 95% correctly get no code | |

The range is the 95% margin of error: on 125 notes, "56%" cannot be told apart from 48% or 64%.
**Fresh is the hard test**: rare conditions, drawn at random, two notes in three not in English.
**The unseen half of the first table is the everyday test.** Both were written by an AI model, not by a
clinic. `python scripts/coder_check.py make` prepares 50 of these notes for a trained coder to check.

### It knows when it is guessing

The page says how sure the search is of each condition. For the main one, on the 197 notes it was not
fitted on (v2 and fresh):

| The page says | Exact code right |
|---|---|
| Likely right | 84% (48 of 57) |
| Check the exact type | 53% (20 of 38), right condition 84% |
| Compare before using | 42% (10 of 24) |
| Only a guess | 26% (14 of 54) |

A condition from the note's own list says "Named in the note": right 37 of 46 times on the unseen
everyday notes, but only 5 of 22 times on the rare ones. "Mentioned in passing": 16 of 25.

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
2. **Every condition.** Each clause of the note is looked up in the WHO terms. A clause names a
   condition only if it holds *every* word of a term, close together. The assessment and "this is ..."
   count most. Past illness, family history, questions, warnings and symptoms explained by a
   diagnosis are left out, and so is anything only suspected ([daktari/conditions.py](daktari/conditions.py)).
3. **AI, one call.** Qwen 3.8 27B on Groq gets the note and 32 to 56 candidates, lists every condition
   and can only pick from that list. It asks for a second search only when nothing fits a condition.
4. **Check.** For each condition the page says, in plain words, whether both methods gave the same
   answer. A quote is shown only if it is really in the note.

5. **The coder decides.** Each condition has Accept, Change and Reject, a search for another code, and a
   box for codes the app missed. The final codes can be copied or downloaded as a spreadsheet file, with
   what was suggested beside what was chosen. Decisions stay in the page and are never sent. All of it
   works with the keyboard alone.

If the AI is slow, out of quota or switched off, the search answer is returned. If the AI says that
nothing fits, the page says so.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m uvicorn app:app --reload     # http://localhost:8000
.venv/bin/python -m pytest -q
node --test tests/review.test.mjs                # the page's own logic; needs Node 20 or later, no packages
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
| `web/review.js` | what the coder decided, and the download |
| `scripts/` | evaluation, tuning, and how the data was made |

Known gaps: Hindi and Swahili have no WHO translation here, so they rely on a small glossary and
English loanwords. Neither glossary has been checked by a clinician who speaks the language. A
condition described only in other words ("pressure is 158 over 98") is often missed without AI.
The reasons behind each choice are in [DECISIONS.md](DECISIONS.md).
