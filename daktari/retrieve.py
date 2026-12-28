"""Search over ICD-11 leaf codes: the no-AI engine, and the candidate list for the AI.

Two scores are combined:
- phrase: the best single WHO term for the code, scored by how much of the note's weight it
  catches times how much of the *term* is covered. "Gastritis" covers all of "Gastritis,
  unspecified" but a third of "Chronic atrophic gastritis", so detail the note never gave
  counts against a code.
- bm25: the classic bag-of-words score over everything known about the code. It still finds
  the right area when no single term matches well.
Whole notes also get a meaning-based score (semantic.py) when the model is installed.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import semantic
from .index import INDEX_PATH, load_who
from .mms import MMS
from .text import assessment_spans, clean, sections, tokens


@dataclass
class Params:
    k1: float = 1.2
    b: float = 0.6
    dx: float = 5.0        # weight of words in the stated diagnosis
    plan: float = 0.3      # weight of words in the plan / treatment part
    phrase: float = 2.0    # share of the phrase score against bm25
    cover: float = 0.75    # how hard uncovered term words are punished
    title: float = 1.1     # bonus for matching the official title rather than a synonym
    # Is there a condition in the text at all? Chosen on dev, synth_v1 and half of no_condition.
    close: float = 0.835   # a sentence this close in meaning to a WHO term, or
    whole: float = 9.0     # a WHO term found in full whose words carry this much weight, or
    words: float = 16.0    # without the model: a term match this strong


@lru_cache(maxsize=1)
def load_synonyms() -> dict[str, list[str]]:
    """English WHO title + index terms per code, shown to the AI as "aka"."""
    out = {}
    for code, rec in load_who("en").items():
        out[code] = list(dict.fromkeys(
            s for s in [rec.get("title", "")] + rec.get("terms", []) + rec.get("incl", []) if s))
    return out


class Retriever:
    def __init__(self, mms: MMS, path: Path = INDEX_PATH, params: Params | None = None):
        self.mms, self.p = mms, params or Params()
        z = np.load(path)
        self.vocab = {w: i for i, w in enumerate(z["vocab"].tobytes().decode().split("\n"))}
        self.leaves = z["leaves"].tobytes().decode().split("\n")
        self.idf, self.dl = z["idf"], z["dl"]
        self.code_ptr, self.code_idx, self.code_tf = z["code_ptr"], z["code_idx"], z["code_tf"]
        self.term_ptr, self.term_idx = z["term_ptr"], z["term_idx"]
        self.term_code, self.term_title = z["term_code"], z["term_title"]
        self.term_mass = z["term_mass"]
        self.avgdl = float(self.dl.mean())
        self.semantic = semantic.load(self.leaves)

    def query_weights(self, text: str) -> dict[str, float]:
        q: dict[str, float] = defaultdict(float)
        body, plan = sections(clean(text))
        for t in set(tokens(body)):
            q[t] = 1.0
        for t in set(tokens(plan)):
            q[t] = max(q[t], self.p.plan)
        for span in assessment_spans(body):
            for t in set(tokens(span)):
                q[t] = max(q[t], self.p.dx)
        return dict(q)

    def _word_scores(self, q: dict[str, float]) -> tuple[np.ndarray | None, float, float]:
        """Scores per code, the weight of the heaviest WHO term found in full, and the best match."""
        p = self.p
        ids = [(self.vocab[t], w) for t, w in q.items() if t in self.vocab]
        if not ids:
            return None, 0.0, 0.0
        n = len(self.leaves)
        bm = np.zeros(n, np.float32)
        got = np.zeros(len(self.term_code), np.float32)     # weighted idf caught by each term
        cov = np.zeros(len(self.term_code), np.float32)     # unweighted idf caught
        norm = p.k1 * (1 - p.b + p.b * self.dl / self.avgdl)
        for i, w in ids:
            s = slice(self.code_ptr[i], self.code_ptr[i + 1])
            c, f = self.code_idx[s], self.code_tf[s]
            bm[c] += w * self.idf[i] * f * (p.k1 + 1) / (f + norm[c])
            t = self.term_idx[self.term_ptr[i]:self.term_ptr[i + 1]]
            got[t] += w * self.idf[i]
            cov[t] += self.idf[i]
        hit = np.nonzero(got)[0]
        val = got[hit] * (cov[hit] / self.term_mass[hit]) ** p.cover
        whole = float(cov[hit][cov[hit] > 0.99 * self.term_mass[hit]].max(initial=0.0))
        best = float(val.max())
        val *= np.where(self.term_title[hit], p.title, 1.0)
        ph = np.zeros(n, np.float32)
        np.maximum.at(ph, self.term_code[hit], val)
        return bm / max(1e-6, float(bm.max())) + p.phrase * ph / max(1e-6, float(ph.max())), whole, best

    def _top(self, score: np.ndarray | None, k: int) -> list[tuple[str, float]]:
        if score is None:
            return []
        k = min(k, len(score))
        top = np.argpartition(-score, k - 1)[:k]
        top = top[np.lexsort((top, -score[top]))]
        return [(self.leaves[i], float(score[i])) for i in top if score[i] > 0]

    def look(self, text: str, k: int = 50) -> tuple[list[tuple[str, float]], bool]:
        """The best codes, and whether the text holds a condition at all. Scores only compare
        codes with each other, so "I love pizza" also has a best code: the second value is what
        tells the two apart."""
        score, whole, best = self._word_scores(self.query_weights(text))
        found = whole >= self.p.whole
        if self.semantic and text.strip():
            meaning, close = self.semantic.scores(text)
            found = found or close >= self.p.close
            score = meaning if score is None else score / max(1e-6, float(score.max())) + meaning
        elif not self.semantic:
            found = found or best >= self.p.words
        return self._top(score, k), found

    def search(self, text: str, k: int = 50) -> list[tuple[str, float]]:
        return self.look(text, k)[0]

    def search_terms(self, terms: list[str], k: int = 50) -> list[tuple[str, float]]:
        """Search with short diagnosis phrases (e.g. the AI's English wording)."""
        q: dict[str, float] = {}
        for rank, term in enumerate(terms):
            for t in tokens(term):
                q[t] = max(q.get(t, 0.0), 1.0 / (1 + 0.5 * rank))
        return self._top(self._word_scores(q)[0], k)
