"""Build and load the search index (data/index.npz).

Building reads eight WHO files and takes a while; loading the result takes a fraction of a
second, which is what a serverless cold start needs. Rebuild with `python -m daktari.index`
after changing the WHO data or the tokenizer.

Two views of the same data are stored:
- terms: every WHO title, index term and inclusion, in every language, as its own small
  document. "Gastritis" can then match the *whole* of one term and only part of another.
- codes: one bag of words per code (title, synonyms, parent titles), for BM25.
"""
from __future__ import annotations

import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .mms import MMS, ROOT
from .text import tokens

WHO_DIR = ROOT / "data" / "who"
INDEX_PATH = Path(os.environ.get("DK_INDEX") or ROOT / "data" / "index.npz")
LANGS = ("en", "ar", "de", "es", "fr", "pt", "ru", "zh")
W_TITLE, W_SYNONYM, W_ANCESTOR = 3.0, 2.0, 1.0


def load_who(lang: str) -> dict[str, dict]:
    with gzip.open(WHO_DIR / f"{lang}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def _labels(rec: dict) -> list[str]:
    return [s for s in [rec.get("title", "")] + rec.get("terms", []) + rec.get("incl", []) if s]


def _csr(rows: list[list[tuple[int, float]]]):
    ptr = np.zeros(len(rows) + 1, np.int32)
    ptr[1:] = np.cumsum([len(r) for r in rows])
    idx = np.fromiter((i for r in rows for i, _ in r), np.int32, int(ptr[-1]))
    val = np.fromiter((v for r in rows for _, v in r), np.float32, int(ptr[-1]))
    return ptr, idx, val


def build(path: Path = INDEX_PATH) -> None:
    mms = MMS()
    leaves = [c for c, r in mms.by_code.items() if r["leaf"]]
    who = {lang: load_who(lang) for lang in LANGS}
    vocab: dict[str, int] = {}

    def tid(t: str) -> int:
        return vocab.setdefault(t, len(vocab))

    term_code: list[int] = []
    term_tokens: list[frozenset[int]] = []
    term_title: list[bool] = []
    doc_tf: list[dict[int, float]] = []
    dl: list[float] = []
    for li, code in enumerate(leaves):
        tf: dict[int, float] = defaultdict(float)
        for t in tokens(mms.title(code), expand=False):
            tf[tid(t)] += W_TITLE
        en = _labels(who["en"].get(code, {}))
        for t in {t for s in en for t in tokens(s, expand=False)}:
            tf[tid(t)] += W_SYNONYM
        for anc in mms.ancestors(code):
            for t in tokens(mms.title(anc), expand=False):
                tf[tid(t)] += W_ANCESTOR
        # Length counts English only, so extra languages do not make a code look "long".
        dl.append(sum(tf.values()))
        seen: dict[frozenset[int], int] = {}
        for lang in LANGS:
            for n, label in enumerate(_labels(who[lang].get(code, {}))):
                ids = frozenset(tid(t) for t in tokens(label, expand=False))
                if not ids:
                    continue
                for i in ids:
                    if i not in tf:
                        tf[i] = W_SYNONYM
                if ids in seen:
                    term_title[seen[ids]] |= n == 0
                    continue
                seen[ids] = len(term_code)
                term_code.append(li)
                term_tokens.append(ids)
                term_title.append(n == 0)
        doc_tf.append(dict(tf))

    df = Counter(i for d in doc_tf for i in d)
    n = len(leaves)
    idf = np.array([np.log(1 + (n - df[i] + 0.5) / (df[i] + 0.5)) for i in range(len(vocab))],
                   np.float32)
    code_post: list[list] = [[] for _ in vocab]
    for li, d in enumerate(doc_tf):
        for i, f in d.items():
            code_post[i].append((li, f))
    term_post: list[list] = [[] for _ in vocab]
    for ti, ids in enumerate(term_tokens):
        for i in ids:
            term_post[i].append((ti, 0.0))
    cp, ci, cv = _csr(code_post)
    tp, ti_, _ = _csr(term_post)
    np.savez_compressed(
        path, vocab=np.frombuffer("\n".join(vocab).encode(), np.uint8),
        leaves=np.frombuffer("\n".join(leaves).encode(), np.uint8), idf=idf,
        dl=np.array(dl, np.float32), code_ptr=cp, code_idx=ci, code_tf=cv,
        term_ptr=tp, term_idx=ti_, term_code=np.array(term_code, np.int32),
        term_title=np.array(term_title, bool),
        term_mass=np.array([sum(float(idf[i]) for i in ids) for ids in term_tokens], np.float32),
        term_len=np.array([len(ids) for ids in term_tokens], np.int16))
    print(f"{len(leaves)} codes, {len(term_code)} terms, {len(vocab)} words "
          f"-> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build()
