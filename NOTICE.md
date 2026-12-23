# Data sources

**ICD-11.** International Classification of Diseases, Eleventh Revision (ICD-11), World Health
Organization (WHO) 2019, https://icd.who.int/browse11. Licensed under the Creative Commons
Attribution-NoDerivatives 3.0 IGO licence (CC BY-ND 3.0 IGO).

`data/mms-2026-01.json` and `data/who/*.json.gz` hold WHO codes, titles, URIs, index terms,
inclusions, exclusions and shortened definitions from release 2026-01. Labels are unchanged. Keep the code, title and
URI together, and this notice with them, if you reuse the files. `data/index.npz` is a search
index computed from them. WHO does not endorse this project.

Not from WHO: the abbreviations, everyday phrases and Swahili glossary in `daktari/text.py`.

**Embedding model.** `data/model/` holds the quantized ONNX file and tokenizer of
[granite-embedding-97m-multilingual-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2)
by IBM, unchanged, under the Apache License 2.0 (`data/model/LICENSE`, which covers that folder only).

**Test notes.** `data/notes/dev.jsonl` is a set of 60 labelled outpatient notes. The `synth_*.jsonl` notes were written by Claude Sonnet 5.5
(`scripts/make_synth.py`) and describe no real patient.
