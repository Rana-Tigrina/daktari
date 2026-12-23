"""Behaviour that must hold on a public site. Groq is replaced by a fake; no network is used."""
import io
import json
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as web  # noqa: E402
from daktari import files, guard as g, offline  # noqa: E402
from daktari.llm import AIUnavailable, GroqCoder, candidates, evidence_found  # noqa: E402
from daktari.redact import redact  # noqa: E402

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


def ans(codes, fits=True, evidence="Acute cystitis", diagnosis="Acute cystitis"):
    return {"diagnosis": diagnosis, "other_names": [], "fits": fits, "codes": codes, "evidence": evidence}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "guard", g.Guard(g.Counter()))
    monkeypatch.setattr(svc, "ai", fake([]))
    return TestClient(web.app)


def post(client, text=NOTE, ai=False, **kw):
    return client.post("/api/code", json={"text": text, "ai": ai}, **kw)


def test_no_ai_answer_is_explained(client):
    r = post(client).json()
    assert r["codes"][0]["code"].startswith("GC00") and r["engine"] == "search"
    for c in r["codes"]:  # licence: code, title and URI always travel together
        assert svc.mms.is_leaf(c["code"]) and c["title"] and c["uri"].startswith("http://id.who.int/")


def test_page_and_headers(client):
    r = client.get("/")
    assert "ICD-11" in r.text and "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/.env").status_code == 404 and client.get("/../app.py").status_code == 404


@pytest.mark.parametrize("body,status", [
    (b"nope", 400), (b"[]", 400), (b'{"text": 5}', 422), (b'{"text": "hi"}', 422),
    (json.dumps({"text": "a" * 12_001}).encode(), 413), (b"x" * 200_000, 413)])
def test_bad_input(client, body, status):
    assert client.post("/api/code", content=body).status_code == status


def test_other_sites_are_refused(client):
    assert post(client, headers={"sec-fetch-site": "cross-site"}).status_code == 403


def test_request_limit(client):
    codes = [post(client).status_code for _ in range(g.REQ_PER_MIN + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}


def test_forwarded_ip_is_not_trusted_off_vercel(client):
    codes = [post(client, headers={"x-real-ip": f"1.1.1.{i}"}).status_code for i in range(g.REQ_PER_MIN + 1)]
    assert codes[-1] == 429


def test_ai_answer(client, monkeypatch):
    base = post(client).json()["codes"][0]["code"]
    monkeypatch.setattr(svc, "ai", fake([ans([base])]))
    r = post(client, ai=True).json()
    assert (r["engine"], r["check"], r["evidence"]) == ("ai", "agree", "Acute cystitis")


def test_visitor_ai_limit_falls_back_to_search(client, monkeypatch):
    base = post(client).json()["codes"][0]["code"]
    monkeypatch.setattr(svc, "ai", fake([ans([base])] * 9))
    r = [post(client, ai=True).json() for _ in range(g.AI_PER_MIN + 1)]
    assert r[-1]["engine"] == "search" and r[-1]["notice"] and r[-1]["codes"]


def test_global_ai_limit(client, monkeypatch):
    monkeypatch.setattr(g, "AI_GLOBAL_DAY", 0)
    seen = []
    monkeypatch.setattr(svc, "ai", fake([], seen))
    r = post(client, ai=True).json()
    assert r["engine"] == "search" and r["codes"] and not seen


@pytest.mark.parametrize("bad", [429, 401, 500, "not json", "[]", ans(["ZZ99", "1F40.Z"]), {"codes": 5}])
def test_ai_failure_still_answers(client, monkeypatch, bad):
    monkeypatch.setattr(svc, "ai", fake([bad, bad]))
    r = post(client, ai=True).json()
    assert r["engine"] == "search" and r["notice"] and r["codes"][0]["code"].startswith("GC00")


def test_429_starts_a_cooldown():
    ai = fake([429])
    with pytest.raises(AIUnavailable):
        ai.code(NOTE)
    assert not ai.available


def test_second_search_only_when_nothing_fits():
    seen = []
    ai = fake([ans([], fits=False, diagnosis="Tension-type headache"), ans(["8A81.Z"], evidence="maumivu ya kichwa")], seen)
    text = "Mgonjwa ana shida ya muda mrefu sana, maumivu ya kichwa."
    target = next(c for c in candidates(svc.mms, svc.retriever, text, ["Tension-type headache"]) if c.startswith("8A81"))
    ai = fake([ans([], fits=False, diagnosis="Tension-type headache"), ans([target])], seen)
    assert ai.code(text)["codes"] == [target] and len(seen) == 2


def test_request_shape_and_redaction(client, monkeypatch):
    seen = []
    monkeypatch.setattr(svc, "ai", fake([ans([], fits=True)] * 2, seen))
    post(client, "Name: Jane Wanjiru\nPhone 0712 345 678\n" + NOTE, ai=True)
    prompt = seen[0]["messages"][1]["content"]
    assert "Wanjiru" not in prompt and "345" not in prompt and "Acute cystitis" in prompt
    assert seen[0]["reasoning_effort"] == "none" and len(prompt) < 9000


def test_redact_keeps_clinical_numbers():
    s = "BP 118/76, T 38.9, Coartem 80/480 BD x3/7, Hb 13.4, MS relapse, id reaction on hands, 2026-12-01"
    assert redact(s) == s
    assert redact("Mrs Achieng Otieno, a@b.co, MRN: 88213, DOB 12/03/1980") == "Mrs [name], [email], MRN [id], DOB [date]"


def test_evidence_must_be_in_note():
    assert evidence_found("acute  CYSTITIS", NOTE)
    assert not evidence_found("acute pyelonephritis", NOTE) and not evidence_found("", NOTE)


def docx(xml):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml)
    return b.getvalue()


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def test_files():
    assert files.extract("Dx: grippe à virus".encode("cp1252")) == "Dx: grippe à virus"
    assert files.extract(docx(f"<w:document {W}><w:p><w:r><w:t>A: Gout</w:t></w:r></w:p></w:document>")) == "A: Gout"
    from reportlab.pdfgen.canvas import Canvas
    b = io.BytesIO(); c = Canvas(b); c.drawString(50, 700, "A: Acute gout"); c.save()
    assert "Acute gout" in files.extract(b.getvalue())


@pytest.mark.parametrize("data", [
    b"", b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 9, b"%PDF-1.4 broken", b"PK\x03\x04broken",
    docx("<!DOCTYPE x [<!ENTITY a 'b'>]><x>&a;</x>"), docx("<a>" + " " * 6_000_000 + "</a>")])
def test_hostile_files(client, data):
    assert client.post("/api/extract", content=data).status_code == 422


def test_accuracy_floor():
    """Guards the no-AI engine against a careless change (measured: 0.750 on dev)."""
    rows = [json.loads(x) for x in open(Path(__file__).parent.parent / "data/notes/dev.jsonl")]
    right = sum(offline.predict(svc.mms, svc.retriever, x["text"])[0] in x["gold"] for x in rows)
    assert right / len(rows) >= 0.72


def test_meaning_search_links_languages():
    """Gaps between similarities are small in this model, so what matters is the order."""
    enc = svc.retriever.semantic.encode
    english = enc(["headache", "high blood pressure", "kidney stones", "chickenpox"])
    spanish = enc(["dolor de cabeza", "presión arterial alta", "cálculos renales", "varicela"])
    assert (spanish @ english.T).argmax(1).tolist() == [0, 1, 2, 3]


def test_word_search_works_without_the_model(client, monkeypatch):
    monkeypatch.setattr(svc.retriever, "semantic", None)
    assert post(client).json()["codes"][0]["code"].startswith("GC00")


def test_escaped_line_breaks_are_read_as_lines(client):
    broken = json.dumps(NOTE)[1:-1]
    assert "\\n" in broken and post(client, broken).json()["codes"] == post(client).json()["codes"]


def test_check_messages_name_the_other_answer(client, monkeypatch):
    cands = candidates(svc.mms, svc.retriever, NOTE)
    base = post(client).json()["codes"][0]["code"]
    sibling = next(c for c in cands if c != base and c[:4] == base[:4])
    other = next(c for c in cands if c[:4] != base[:4])
    for code, check in ((sibling, "detail"), (other, "review")):
        monkeypatch.setattr(svc, "ai", fake([ans([code])]))
        r = post(client, ai=True).json()
        assert r["check"] == check and base in r["why"] and svc.mms.title(base) in r["why"]
