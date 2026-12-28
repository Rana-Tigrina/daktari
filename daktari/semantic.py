"""Meaning-based scores from Granite Embedding 97M R2 (IBM, Apache 2.0), run on this server.

Word search misses a condition described in other words. Here each WHO term is a vector made
ahead of time (`python -m daktari.semantic`, a few minutes), and a visitor's note is embedded
when it arrives. Alone this is worse than word search; blended in, it is better (DECISIONS D7).
"""
from __future__ import annotations

import os
import re

import numpy as np

from .mms import MMS, ROOT
from .text import clean, gloss, sections

MODEL_DIR = ROOT / "data" / "model"
VECTORS = ROOT / "data" / "semantic.npz"
W_NOTE, W_SENTENCE = 0.15, 0.3   # chosen on dev and synth_v1
MAX_TOKENS, MAX_SENTENCES, MAX_NOTE = 256, 40, 1500
TERMS_PER_CODE = 6
_SPLIT = re.compile(r"[\n.;?!।؟]+|\b(?:doctor|patient|daktari|mgonjwa):")


class Encoder:
    def __init__(self, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        self.model = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), opt, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tok.no_padding()

    def __call__(self, texts: list[str], batch: int = 16) -> np.ndarray:
        """Unit vectors, one per text. Similar lengths are batched together to waste less work."""
        ids = [e.ids if len(e.ids) <= MAX_TOKENS else e.ids[:MAX_TOKENS - 1] + e.ids[-1:]
               for e in self.tok.encode_batch(texts)]
        order = np.argsort([len(i) for i in ids])
        out = np.zeros((len(texts), 384), np.float32)
        for a in range(0, len(texts), batch):
            part = order[a:a + batch]
            x = np.zeros((len(part), max(len(ids[i]) for i in part)), np.int64)
            mask = np.zeros_like(x)
            for row, i in enumerate(part):
                x[row, :len(ids[i])], mask[row, :len(ids[i])] = ids[i], 1
            out[part] = self.model.run(None, {"input_ids": x, "attention_mask": mask})[0][:, 0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def _spread(s: np.ndarray) -> np.ndarray:
    """0 at the 200th best code, 1 at the best: raw similarities all sit close together."""
    low = np.partition(s, -200)[-200]
    return np.clip((s - low) / (s.max() - low + 1e-6), 0, None)


class Semantic:
    def __init__(self, leaves: list[str]):
        z = np.load(VECTORS)
        if z["leaves"].tobytes().decode().split("\n") != leaves:
            raise ValueError("semantic.npz does not match the index: run python -m daktari.semantic")
        self.vectors = z["vectors"].astype(np.float32) / 127
        self.start = z["start"]
        self.encode = Encoder()

    def scores(self, text: str) -> tuple[np.ndarray, float]:
        """A score per code, and how close the best sentence came to any WHO term (0 to 1)."""
        note = sections(gloss(text))[0][:MAX_NOTE]
        body = sections(clean(text))[0]
        sents = [s.strip() for s in _SPLIT.split(body) if len(s.strip()) > 7][:MAX_SENTENCES]
        # best term per code, then for sentences the best sentence
        sim = np.maximum.reduceat(self.encode([note] + sents) @ self.vectors.T, self.start, axis=1)
        close = sim[1:].max(0) if sents else sim[0]
        return W_NOTE * _spread(sim[0]) + W_SENTENCE * _spread(close), float(close.max()) if sents else 0.0


def load(leaves: list[str]) -> Semantic | None:
    """None when switched off (SEMANTIC=0) or not installed; word search then works alone."""
    if os.environ.get("SEMANTIC") == "0" or not VECTORS.exists() or not (MODEL_DIR / "model.onnx").exists():
        return None
    try:
        return Semantic(leaves)
    except ImportError:
        return None


def build() -> None:
    from .index import load_who
    mms, en = MMS(), load_who("en")
    leaves = [c for c, r in mms.by_code.items() if r["leaf"]]
    texts, start = [], []
    for c in leaves:
        r = en.get(c, {})
        start.append(len(texts))
        texts += list(dict.fromkeys([mms.title(c)] + r.get("incl", [])[:3] + r.get("terms", [])))[:TERMS_PER_CODE]
    v = Encoder(threads=max(1, (os.cpu_count() or 4) - 2))(texts, batch=128)
    save(v, np.array(start), leaves)


def save(v: np.ndarray, start: np.ndarray, leaves: list[str]) -> None:
    np.savez(VECTORS, vectors=np.round(v * 127).astype(np.int8), start=start.astype(np.int32),
             leaves=np.frombuffer("\n".join(leaves).encode(), np.uint8))
    print(f"{len(v)} terms -> {VECTORS} ({VECTORS.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build()
