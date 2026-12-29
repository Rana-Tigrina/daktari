# Decisions

Each entry: what was decided, the options, and what settled it. All 2026-12-23.

## D1. A fresh project
Only the code, data and scripts still in use were carried over from an earlier version. Docker,
the budget guard for paid models and old result logs were left behind.

## D2. One AI call per note
- **Before:** two full runs of extract-then-choose, about four calls a note, on a paid model.
- **Limits:** Groq's rate-limit page lists about 10 requests a minute, 100 a day, 8K tokens a
  minute and 200K a day for `qwen/qwen3.8-27b`. Four calls a note would serve 25 notes a day.
- **Chosen:** one call that picks from 32 search candidates, and a second only when the model says
  none fits. The prompt is capped so a typical note stays well under the per-minute limit.
- **Cost of this:** the second opinion is gone. Agreement with the search engine replaces it as
  the "how much should I check this" signal. That signal is **not yet measured**.
- **Risk:** the model is marked Preview and can be withdrawn. `GROQ_MODEL` switches it.

## D3. A better engine without AI, since most traffic may use it
- **Seen in the misses (dev and v1 only):** specific codes beat the plain one ("gastritis" gave
  "chronic atrophic gastritis"); French and Portuguese function words matched noise; long synonym
  lists diluted an exact match.
- **Changes:** score each WHO term by itself with a coverage penalty; stop words for the other
  languages; plan text counts less; more abbreviations and everyday phrases; six-letter word
  openings as extra tokens, which link cognates across languages.
- **Measured, top-1 / top-3:**

| | dev | v1 (audited) | v2 (held out) |
|---|---|---|---|
| before | 0.500 / 0.717 | 0.368 / 0.500 | 0.344 / 0.464 |
| after | 0.700 / 0.867 | 0.579 / 0.728 | 0.520 / 0.680 |

- **Word openings compared at 0, 5, 6 and 7 letters:** best tuning score 0.655, 0.652, 0.692, 0.681.
- **Honesty about v2:** settings were chosen on dev and v1. v2 was scored after they were frozen,
  and again after adding four Swahili body-part words, with the same result. Its individual
  misses were not read. Some phrases were added because of misses in dev and v1, so those two
  sets flatter the engine.

## D4. A prebuilt index
Building at start-up took about 6 s and 400 MB. Loading `data/index.npz` takes about 1 s and
250 MB, which matters because a serverless site starts cold often.

## D5. Guardrails for a public site with one free key
- Limits per visitor and for everyone, counted in Redis when present and in memory otherwise.
- The key belongs on Groq's free plan, so abuse ends in refusals and not a bill.
- Every AI failure returns the search answer.
- The model can only return codes it was offered, and its quote must be found in the note, so a
  note that tries to give it instructions cannot put free text in the code field.
- Uploads are identified by content, with limits on size, pages and unpacked XML.

## D6. The visitor sees the text before it is coded
An upload fills the note box and does not submit. People can remove identifiers first, and AI
can be switched off, which keeps the note on this server.

## D7. Embeddings, blended into the word search
- **Why:** word search misses a condition described in other words.
- **Options:** multilingual-e5-small (118 MB, published retrieval score 50.9), Bekko a25m (199 MB,
  57.5), Granite 97M R2 (98 MB, 59.6). The scores come from the Bekko paper and the Granite model
  card. Only Granite was tested here: smallest, highest score, Apache 2.0.
- **Measured on tuning notes (dev / v1 top-1):** word search 0.70 / 0.58; embeddings alone, best
  variant 0.43 / 0.36; blended 0.77 / 0.63. So embeddings support the word search, not replace it.
- **Chosen blend:** whole note 0.15, best sentence 0.30, word search 1. Embedding only the stated
  diagnosis added nothing on top.
- **Held out (v2), scored once with the blend frozen:** top-1 0.520 to 0.568, top-3 0.680 to 0.704.
  Seven notes became right and one became wrong. English gained most (0.529 to 0.608); other
  languages moved little (0.514 to 0.541), which was not what we expected.
  Similarities between right and wrong matches across languages are close in this model.
- **AI candidate list:** the right code is on it for 86% of v2 notes, up from 82%.
- **In the app** the same sets score 0.750, 0.596 and 0.568. Batches differ from the experiment,
  and this 8-bit model's output shifts slightly with batch make-up. Those are the README numbers.
- **Cost:** about 0.45 s a note on one CPU thread, 730 MB of memory, 344 MB of the 500 MB
  function limit. Measured on an ARM Mac; not yet checked on Vercel's x86 servers.

## D8. Safe answers before better answers (28 December 2026)
- **No code is an answer.** The search always has a best code, so "I love pizza and football" got
  one. Scores only compare codes with each other. What separates a note from other text is how
  close its best sentence is to any WHO term, or whether a WHO term appears in full. The cut-off
  was chosen on dev, v1 and half of `no_condition.jsonl`. Real notes refused: 2 of 299, and
  neither had a right answer before. Other text refused: 57 of 60.
- **The AI's "nothing fits" is respected.** It used to be replaced by the search answer. If the
  search does see a condition, its code is shown with a warning.
- **Denied findings.** Rules in `daktari/negation.py`, chosen over a model because each decision
  can be read and tested. This was expected to matter a lot and did not: right answers went from
  186 to 186 of 299, top 3 from 232 to 235. It is kept because "Pneumonia ruled out" must not
  become pneumonia, and because the AI's candidate list gets better (v2: 0.856 to 0.880 in the
  first 32 hits).
- **One dev note was lost (dev-011).** It had been right only because symptoms the note denies were
  counted. The code was not bent to win it back.
- **Names.** A word counts as clinical, not a name, if WHO uses it in 20 terms or more. That keeps
  "Hodgkin Lymphoma, 45M" and removes "John Smith, 45M".

## D9. A fresh test set, and saying how sure the search is (28 December 2026)
- **Why a new set.** v2 had been scored several times while decisions were made, so it was no longer
  untouched. `fresh.jsonl` has 72 codes drawn at random (none used before) and notes written by a
  separate model session that saw only the codes, not this project. The result, 39%, is clearly
  below v2's 58%. It is reported first because it is the honest answer to "how good is it?".
- **Weak labels in it.** The writer flagged about ten vague codes (for example MC21.Z and FB80.Z)
  as hard to write for. They were kept: removing notes after seeing the score would bend it.
- **How sure.** Eleven signals were tried on dev and v1: the lead over the second and third code,
  closeness in meaning, whether the diagnosis was found, whether both searches agree, and others.
  The two leads alone gave an AUC of 0.84 in 10-fold cross-validation; all eleven gave 0.84 too.
  (AUC: the chance that a right answer gets a higher score than a wrong one. 0.5 is a coin toss.)
  Two weights can be explained and cannot overfit much, so two it is. AUC on v2 and fresh: 0.78.
  When the first two codes are the same condition, the page says that only the type is open. On v2
  and fresh those answers named the right condition 36 of 45 times, but the exact code 23 of 45.
- **Model settings.** gpt-oss and Qwen take different reasoning options, and Groq refuses the wrong
  ones, so each family has its own. The model name stays a setting (`GROQ_MODEL`).

## D10. A code for every condition (28 December 2026)
- **Why:** a visit is billed and counted by all its conditions. The main code alone finds about one
  in four of them.
- **Options:** (a) take the first few hits of the whole-note search: 41% found, 39% of the codes right
  on the unseen half. (b) Compare each sentence with WHO terms by meaning: on the practice half, right and
  wrong matches had nearly the same scores. (c) Look each clause up in the WHO terms and accept only
  a term whose every word is there. (c) was chosen: 71% found, 75% right, no model to train, and each
  code can point at its words.
- **The test set.** 64 notes with 2 to 4 of 76 common conditions, written by a separate model session, in a
  practice half and an unseen half. A second session labelled all 64 without seeing the labels and
  agreed on all 182. It is the same kind of model, so this shows the labels are consistent, not that
  they are correct. That needs a person: `scripts/coder_check.py`.
- **Labels changed before the first score on the unseen half.** WHO's index gives plain "hypothyroidism"
  the code 5A00.Z, plain "eczema" EA8Z and "hay fever" CA08.00. Eight labels that said something
  more exact, or less exact, than the note were changed to these.
- **85% against 71%.** The practice half was read while the rules were written, so its score flatters
  them. The unseen half was scored a handful of times while the rules settled, but its
  misses were never read. Quote 71%.
- **One label per note is not enough here.** On the older sets a second code always counts as wrong,
  even "known diabetic on metformin". So those sets only judge the main code.
- **Main code.** With two or more conditions in the assessment, the whole-note search is not trusted
  unless it is sure: on the practice notes it was wrong every time the two disagreed (7 of 7). The price: on v1 three single-condition
  notes that named two illnesses lost their right main code, so v1 went from 61% to 59%. With several
  conditions the page follows the note's own order, unless the search is sure of another one.
- **AI.** Still one request per visit, because the free plan allows 100 a day. The candidate list
  grows from 32 to at most 56 codes, so that each condition has its own choices.

## D11. The coder has the last word (28 December 2026)
- **Why:** 25% of the codes on unseen notes are wrong and 29% of the conditions are missed, so a tool that
  only shows codes is not safe to use. The page has to make correcting quick.
- **Nothing starts as accepted.** A code counts as final only after a click. Ticking everything in advance
  would lead people to agree without reading.
- **Plain JavaScript, no React.** One page with three buttons per card needs no framework, no build step and
  no packages. The rules sit in `web/review.js`, apart from the page, so Node can test them alone.
- **Nothing is stored on the server.** The decisions are about a patient. They live in the page, and the
  download is the only copy. The page warns before they are lost. The price: no shared history, and
  the app does not learn from corrections by itself.
- **The file** keeps the suggestion beside the decision, so the acceptance rate can be counted later.
  Words from a note that start with "=" are written so that a spreadsheet does not run them.
- **Keyboard.** Every control is a real button, link or field. After an answer the focus moves to its
  heading, and after a choice it goes back to the button it came from.

## D12. A second reader found what the scores did not (28 December 2026)
- Before release, a separate session wrote about 95 short notes of its own and tried to break the app. It
  found 12 problems although every test was green and every score had held. The worst: "HIV negative"
  was given an HIV code, a page of blank lines froze the server, and when the AI said that nothing fits, the
  page still said "Both methods agree".
- Each one now has a test (`tests/test_review_findings.py`) that failed before the fix.
- **Sentences about somebody else, the past or a warning** ("Father had a heart attack", "return if chest pain")
  are now also left out of the whole-note search, unless the sentence holds the diagnosis itself.
- **Suspected is not confirmed.** "Suspected DVT" beside a stated condition gets no code. Alone in a note it
  still does, because the coder then has nothing else to go on.
- **What it teaches:** scores say how often the app is right, not how badly it is wrong. Both are needed.

## D13. The AI must show words for what it adds (29 December 2026)
- **What went wrong:** on the live page the AI added acute pyelonephritis to a plain cystitis note, with no words
  to support it, and coded heartburn beside reflux disease and "raised reading without diagnosis of hypertension"
  beside hypertension, and "ear pain" beside the ear infection that caused it. The worst: in the
  Swahili example "kupima VVU" (test for HIV) became HIV disease. The instructions already forbid all of them,
  so instructions alone are not enough.
- **The rule, in code.** A condition that only the AI found is dropped when it has no words in the note, when
  those words only plan a test or a vaccine (in the languages the app reads) or speak of a relative or the past,
  when it is a symptom noted outside the assessment beside a diagnosis (in a conversation: before the first
  diagnosis), or when its own title says "without diagnosis of" a condition that is listed. What the search also
  found stays.
- **What is not dropped:** a symptom in the assessment, a complaint that comes up in a conversation after the first
  diagnosis, pain in another part of the body, a test with its result, and an answer that stands alone, which is
  shown as "Check this one carefully".
- **The price:** of the 182 labelled conditions in the notes with several conditions, the symptom rule can cost at
  most 2, both in conversations. The rule on missing words cannot be measured without the real AI: a right
  condition with a badly copied quote is lost, and the coder has to add it.
- **One message was wrong.** A card could show the note's words and still say there were none. When the
  search found the same code in the note's own words, that now counts as support.
