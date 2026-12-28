"""How sure the search is, and measuring the AI without spending anything here."""
import json
import sys

import pytest
from helpers import ROOT, ans, fake, notes, one, post, svc, visit

from daktari import offline

sys.path.insert(0, str(ROOT / "scripts"))


def test_level_follows_the_lead_over_the_next_codes():
    assert offline.level([("A", 3.0), ("B", 1.5), ("C", 1.4)]) == "high"
    assert offline.level([("A", 2.0), ("B", 1.99), ("C", 1.98)]) == "low"
    assert offline.level([("FA25.0", 2.0), ("FA25.11", 1.99), ("FA25.10", 1.98)]) == "type"  # gout, but which?
    assert offline.level([("A", 1.0)]) in ("high", "medium", "low", "type")  # fewer than three codes


def test_page_gets_the_level_and_what_it_means(client):
    r = post(client, "A: Acute gout of the right big toe.\nP: colchicine").json()
    assert r["check"] in ("high", "medium", "low", "type") and "test notes" in r["why"]


def test_high_is_right_far_more_often_than_low():
    seen = {"high": [], "type": [], "medium": [], "low": []}
    for x in notes("dev"):
        codes, level = offline.answer(svc.mms, svc.retriever, x["text"])
        seen[level].append(codes[0] in x["gold"])
    assert sum(seen["high"]) / len(seen["high"]) >= 0.9
    assert sum(seen["low"]) / len(seen["low"]) <= 0.5


@pytest.mark.parametrize("model,has,lacks", [
    ("qwen/qwen3.8-27b", {"reasoning_effort": "none", "reasoning_format": "hidden"}, []),
    ("openai/gpt-oss-120b", {"reasoning_effort": "low", "include_reasoning": False}, ["reasoning_format"])])
def test_each_model_family_gets_settings_it_accepts(model, has, lacks):
    seen = []
    ai = fake([ans(["GC00.1"])], seen)
    ai.model = model
    ai.code("A: Acute cystitis")
    assert seen[0]["model"] == model and all(seen[0][k] == v for k, v in has.items())
    assert not [k for k in lacks if k in seen[0]]


def test_measuring_resumes_and_never_stores_note_text(tmp_path):
    from measure_ai import measure, report
    out = tmp_path / "r.jsonl"
    rows = [{"id": "a", "text": "A: Acute cystitis", "gold": ["GC00.1"]}, {"id": "b", "text": "A: Acute gout", "gold": ["FA25.2Z"]}]
    ai = fake([ans(["GC00.1"]), 429])
    assert measure(ai, rows, "dev", out, pause=0) is False       # stopped by the limit, one done
    assert [json.loads(x)["id"] for x in out.read_text().splitlines()] == ["a"]
    ai = fake([ans([next(c for c in ["FA25.2Z"])], evidence="Acute gout")])
    assert measure(ai, rows, "dev", out, pause=0) is True        # goes on with "b" only
    text = out.read_text()
    assert "cystitis" not in text and len(text.splitlines()) == 2
    assert "2 of 2" in report([json.loads(x) for x in text.splitlines()], {"dev": rows})


def test_every_condition_is_measured(tmp_path):
    from measure_ai import measure, report
    out = tmp_path / "r.jsonl"
    rows = [{"id": "a", "text": "A/P: BPH - start tamsulosin; Gout - allopurinol", "gold": ["GA90", "FA25.2Z", "BA00.Z"]}]
    ai = fake([visit(one(["GA90"]), one(["FA25.2Z"]))])
    assert measure(ai, rows, "multi-held", out, pause=0)
    assert "found 2 of 3 conditions, 2 of its 2 codes right" in report([json.loads(out.read_text())], {"multi-held": rows})


def test_a_broken_answer_is_counted_as_wrong_not_dropped(tmp_path):
    from measure_ai import measure
    out = tmp_path / "r.jsonl"
    measure(fake(["not json"]), [{"id": "a", "text": "A: Acute cystitis", "gold": ["GC00.1"]}], "dev", out, pause=0)
    r = json.loads(out.read_text())
    assert r["codes"] == [] and r["error"]
