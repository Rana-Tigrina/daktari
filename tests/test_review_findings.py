"""Problems a second reader found by running the app on their own notes. Each one stays fixed."""
import sys
import time

import pytest
from helpers import ROOT, ans, fake, one, post, svc, visit

from daktari import offline

sys.path.insert(0, str(ROOT / "scripts"))


def found(text):
    return [x["codes"][0] for x in offline.conditions(svc.mms, svc.retriever, text)]


@pytest.mark.parametrize("text", ["A: gout" + "\n" * 11000 + "P: allopurinol", "A: Gout today" + "\n " * 5900, "A: Gout today" + " \t" * 5900])
def test_blank_space_does_not_freeze_the_server(client, text):
    start = time.perf_counter()
    assert post(client, text).status_code == 200
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("text,want,never", [
    ("A: Pneumonia, HIV negative", "CA40", "1C6"),
    ("A: Chronic hepatitis B, HIV negative.", "1E51.0", "1C6"),
    ("A: Dengue fever. Malaria test negative. Typhoid neg.", "1D2", "1A07"),
    ("A: Gout. Ruled out: fracture", "FA25", "N"),
    ("A: Gout. Exclude: typhoid, malaria", "FA25", "1"),
    ("A: Gout. Never had asthma", "FA25", "CA23"),
    ("A: Gout. No longer has asthma", "FA25", "CA23"),
    ("A: Gout. Pneumonia, resolved", "FA25", "CA40"),
    ("A: Gout. Rule out pneumonia", "FA25", "CA40"),
    ("A: Gout. Suspected DVT", "FA25", "BD71"),
    ("A: Gout. ?PE", "FA25", "BB00"),
    ("A: Gout. Possible hypothyroidism", "FA25", "5A00"),
    ("A: Gout. Family Hx: colon cancer", "FA25", "2B"),
    ("A: Gout. Mum had hip fracture", "FA25", "N"),
    ("FH: diabetes, glaucoma. A: Migraine. Insomnia.", "8A80", "9C61"),
    ("Assessment: Scabies. Sister also has scabies and impetigo.", "1G04", "1B72"),
    ("A: Asthma. To return if chest pain or pneumonia develops.", "CA23", "MD30"),
    ("Assessment: Hypothyroidism, stable on levothyroxine. Father had a heart attack.", "5A00", "BA"),
    ("Assessment:\n1. Poorly controlled asthma. Step up inhaler.\n2. Lower back pain. Exercises.", "CA23", "5A24"),
])
def test_only_this_patients_present_conditions(text, want, never):
    codes = found(text)
    assert codes and codes[0].startswith(want) and not [c for c in codes if c.startswith(never)], codes


@pytest.mark.parametrize("text,codes", [
    ("Assessment: Type 2 diabetes diagnosed in 2015 and on metformin. Gout. Hypertension.", {"5A11", "FA25.2Z", "BA00.Z"}),
    ("A: Acute otitis media, mother counselled. Eczema, mother shown how to use cream.", {"AB00", "EA8Z"}),
    ("A:\n1. Asthma, previously well controlled, now worse at night.\n2. Eczema.", {"CA23.32", "EA8Z"}),
    ("A: Gout.", {"FA25.2Z"}),
    ("A: Hypertension. Counselled about stroke and heart attack.", {"BA00.Z"}),
])
def test_present_conditions_are_not_lost(text, codes):
    assert set(found(text)) == codes


def test_gram_negative_is_not_a_denial():
    from daktari.negation import drop_negated
    assert "sepsis" in drop_negated("gram negative sepsis") and "breast" in drop_negated("HER2 negative breast cancer")


@pytest.mark.parametrize("times", [1, 2])
def test_nothing_fits_is_never_shown_as_agreement(client, monkeypatch, times):
    monkeypatch.setattr(svc, "ai", fake([ans(["BA00.Z"], fits=False, evidence="Hypertension, above target")] * 2))
    r = post(client, "A: Hypertension, above target. Review.", ai=True).json()
    assert r["check"] == "review" and "no code that fits" in r["why"]


def test_a_one_word_quote_counts_when_it_names_the_condition(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([visit(one(["BA00.Z"], evidence="HTN"), one(["CA23.32"], evidence="asthma"))]))
    r = post(client, "Dx: HTN, asthma. Refills given today.", ai=True).json()
    assert [x["check"] for x in r["conditions"]] == ["agree", "agree"]


def test_an_alternative_of_one_condition_does_not_hide_another(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([visit(one(["BA00.Z", "5A11"], evidence="Hypertension"))]))
    r = post(client, "A: Hypertension, type 2 diabetes, gout.", ai=True).json()
    assert {x["codes"][0]["code"] for x in r["conditions"] if x["check"] == "left_out"} == {"5A11", "FA25.2Z"}


@pytest.mark.parametrize("raw", ["[]", "null", "[" * 90000])
def test_an_odd_reply_from_the_ai_service_is_only_a_failure(client, monkeypatch, raw):
    import httpx

    from daktari.llm import GroqCoder
    ai = GroqCoder(svc.mms, svc.retriever, key="test", transport=httpx.MockTransport(lambda _: httpx.Response(200, text=raw)))
    monkeypatch.setattr(svc, "ai", ai)
    r = post(client, ai=True).json()
    assert r["engine"] == "search" and r["codes"]


def test_half_an_emoji_and_deep_nesting_are_handled(client):
    for path in ("/api/code", "/api/preview"):
        assert client.post(path, content=b'{"text": "A: Gout \\ud83d today"}').status_code == 200
        assert client.post(path, content=b"[" * 90000).status_code == 400


def test_a_server_failure_is_not_saved_as_a_wrong_answer(tmp_path):
    from measure_ai import label, measure
    out = tmp_path / "r.jsonl"
    assert measure(fake([503]), [{"id": "a", "text": "A: Acute cystitis", "gold": ["GC00.1"]}], "dev", out, pause=0) is False
    assert not out.exists()
    row = {"codes": ["FA25.2Z"], "search": ["BA00.Z"], "search_all": ["BA00.Z", "FA25.2Z"], "quoted": True}
    assert label(row) == "both agree"          # the page compares with the same condition, wherever it stands
