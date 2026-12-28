"""When the text holds no condition, the honest answer is no code. Set: data/notes/no_condition.jsonl."""
import json
import subprocess
import sys

import pytest
from helpers import ROOT, ans, fake, notes, post, svc

from daktari import offline

PIZZA = "I love pizza and football"


def test_search_refuses_text_without_a_condition(client):
    r = post(client, PIZZA).json()
    assert r["codes"] == [] and r["check"] == "none"


def test_ai_saying_nothing_fits_is_respected(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([ans([], fits=False, diagnosis="")] * 2))
    r = post(client, PIZZA, ai=True).json()
    assert r["codes"] == [] and r["check"] == "none"


def test_real_note_the_ai_cannot_place_keeps_the_search_answer_with_a_warning(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([ans([], fits=False)] * 2))
    r = post(client, ai=True).json()
    assert r["codes"][0]["code"].startswith("GC00") and r["check"] == "review"


@pytest.mark.parametrize("part", ["tune", "held"])
def test_refuses_the_whole_set(part):
    texts = [x["text"] for x in notes("no_condition") if x["part"] == part]
    wrong = [t for t in texts if offline.predict(svc.mms, svc.retriever, t)]
    assert len(wrong) <= 2, wrong


@pytest.mark.parametrize("text", ["T2DM, foot ulcer", "Acute gout", "Fever for 3 days", "Tennis elbow", "Migraine with aura"])
def test_short_real_notes_are_not_refused(text):
    assert offline.predict(svc.mms, svc.retriever, text)


def test_command_line_never_invents_an_illness(tmp_path):
    a, b = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    a.write_text('{"id": 1, "text": ""}\n{"id": 2, "text": "Denies chest pain or cough"}\n')
    subprocess.run([sys.executable, "-m", "daktari", str(a), str(b)], cwd=ROOT, check=True)
    assert [json.loads(x)["codes"] for x in b.read_text().splitlines()] == [[], []]
