"""Shared by the tests. Groq is replaced by a fake; no network is used."""
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import app as web  # noqa: E402
from daktari.llm import GroqCoder  # noqa: E402

NOTE = "S: burning on urination x3/7, no fever.\nA: Acute cystitis.\nP: Nitrofurantoin 100mg BD x5/7."
svc = web.service


def fake(answers, seen=None):
    """A Groq stand-in that replies with each answer in turn (dict = content, int = status)."""
    it = iter(answers)

    def handler(req):
        if seen is not None:
            seen.append(json.loads(req.content))
        a = next(it)
        if isinstance(a, int):
            return httpx.Response(a, headers={"retry-after": "40"}, json={})
        content = a if isinstance(a, str) else json.dumps(a)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 9}})
    return GroqCoder(svc.mms, svc.retriever, key="test", transport=httpx.MockTransport(handler))


def one(codes, fits=True, evidence="Acute cystitis", diagnosis="Acute cystitis"):
    return {"diagnosis": diagnosis, "other_names": [], "fits": fits, "codes": codes, "evidence": evidence}


def ans(codes, **kw):
    """What the AI sends back for a visit with one condition; `visit` is for several."""
    return visit(one(codes, **kw))


def visit(*conditions):
    return {"conditions": list(conditions)}


def post(client, text=NOTE, ai=False, **kw):
    return client.post("/api/code", json={"text": text, "ai": ai}, **kw)


def notes(name):
    return [json.loads(x) for x in open(ROOT / f"data/notes/{name}.jsonl", encoding="utf-8")]
