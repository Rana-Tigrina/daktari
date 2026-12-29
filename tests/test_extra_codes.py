"""Codes the real AI added on the page's own examples, though the note did not support them."""
import json
import re

import pytest

from helpers import ROOT, fake, one, post, svc, visit
from daktari.llm import evidence_found

PAGE = (ROOT / "web/app.js").read_text(encoding="utf-8")
SOAP = ("S: 45F c/o burning on passing urine and frequency x3/7. No fever, no flank pain, no vaginal discharge.\n"
        "O: T 36.8, BP 124/78. Mild suprapubic tenderness, no renal angle tenderness.\n"
        "Ix: Urinalysis leucocytes 3+, nitrites positive.\nA: Acute cystitis.\n"
        "P: Nitrofurantoin 100mg BD x5/7, fluids, review if fever.")
THREE = ("71F, blood pressure and knee review.\n"
         "S: Right knee pain on stairs, worse this month. Heartburn most nights since stopping omeprazole. No chest pain, no weight loss.\n"
         "O: BP 158/92, repeat 154/90. Knee crepitus, no effusion.\nA/P:\n"
         "1. Hypertension, above target. Losartan 50 to 100 mg, bloods in 2 weeks.\n"
         "2. Knee osteoarthritis. Exercises, diclofenac gel.\n3. Reflux disease. Restart omeprazole 20 mg.")
CYSTITIS = one(["GC00.1"], evidence="Acute cystitis")
PYELO = one(["GB51"], evidence="", diagnosis="Acute pyelonephritis")
BP = one(["BA00.Z"], evidence="Hypertension, above target", diagnosis="Hypertension")
KNEE = one(["FA01.Z"], evidence="Knee osteoarthritis", diagnosis="Knee osteoarthritis")
REFLUX = one(["DA22.Z"], evidence="Reflux disease", diagnosis="Reflux disease")
HEARTBURN = one(["MD95"], evidence="Heartburn most nights since stopping omeprazole", diagnosis="Heartburn")
READING = one(["MC80.0Z"], evidence="BP 158/92, repeat 154/90", diagnosis="Raised blood pressure reading")


def coded(client, monkeypatch, text, *conditions):
    """The AI may only choose offered codes, so offer all of these whatever the search found."""
    from daktari import llm
    offered = llm.candidates
    monkeypatch.setattr(llm, "candidates", lambda *a, **k: list(dict.fromkeys(offered(*a, **k) + [c for x in conditions for c in x["codes"]])))
    monkeypatch.setattr(svc, "ai", fake([visit(*conditions)] * 2))
    r = post(client, text, ai=True).json()
    assert r["engine"] == "ai"
    return {x["codes"][0]["code"]: x for x in r["conditions"]}


def test_these_are_the_pages_own_examples():
    for note in (SOAP, THREE):
        assert json.dumps(note)[1:-1] in PAGE


def test_a_condition_without_any_words_in_the_note_is_dropped(client, monkeypatch):
    assert set(coded(client, monkeypatch, SOAP, CYSTITIS, PYELO)) == {"GC00.1"}


def test_an_invented_quote_does_not_save_it(client, monkeypatch):
    fever = one(["GB51"], evidence="high fever and flank pain", diagnosis="Acute pyelonephritis")
    assert set(coded(client, monkeypatch, SOAP, CYSTITIS, fever)) == {"GC00.1"}


def test_a_symptom_or_a_reading_beside_the_diagnosis_is_dropped(client, monkeypatch):
    assert set(coded(client, monkeypatch, THREE, BP, KNEE, REFLUX, HEARTBURN, READING)) == {"BA00.Z", "FA01.Z", "DA22.Z"}


def test_without_diagnosis_of_x_never_stands_beside_x(client, monkeypatch):
    text = "Known hypertension, losartan 50 mg daily.\nBP 158/92, repeat 154/90. Losartan up to 100 mg."
    known = one(["BA00.Z"], evidence="Known hypertension", diagnosis="Hypertension")
    assert set(coded(client, monkeypatch, text, known, READING)) == {"BA00.Z"}


# What must stay.
def test_a_symptom_that_is_the_whole_answer_stays(client, monkeypatch):
    got = coded(client, monkeypatch, "S: Heartburn most nights since stopping omeprazole.\nP: Restart omeprazole.", HEARTBURN)
    assert set(got) == {"MD95"}


def test_a_symptom_in_the_assessment_stays(client, monkeypatch):
    dizzy = one(["MB48.Z"], evidence="lightheaded when standing up", diagnosis="Dizziness")
    got = coded(client, monkeypatch, "S: Tired.\nA: Hypertension, above target. Also lightheaded when standing up.\nP: Review.", BP, dizzy)
    assert set(got) == {"BA00.Z", "MB48.Z"}


def test_a_quoted_condition_the_search_missed_stays(client, monkeypatch):
    head = one(["8A81.Z"], evidence="a tight band round the head most days", diagnosis="Tension-type headache")
    got = coded(client, monkeypatch, "A: Hypertension, above target.\nS: Also a tight band round the head most days.", BP, head)
    assert set(got) == {"BA00.Z", "8A81.Z"} and got["8A81.Z"]["check"] == "review"


def test_an_unsupported_answer_that_stands_alone_is_shown_to_be_checked(client, monkeypatch):
    got = coded(client, monkeypatch, SOAP, PYELO)
    assert got["GB51"]["check"] == "review"


def test_the_card_never_shows_the_words_and_says_it_has_none(client, monkeypatch):
    x = coded(client, monkeypatch, SOAP, one(["GC00.1"], evidence=""))["GC00.1"]
    assert x["check"] == "agree" and re.search("acute cystitis", x["words"], re.I)


@pytest.mark.parametrize("quote,real", [
    ("burning on passing urine ... Acute cystitis", True), ("nitrites positive … A: Acute cystitis", True),
    ("burning on passing urine ... kidney infection", False), ("...", False), ("fever ... flank pain", False)])
def test_a_quote_joined_from_two_places_counts_only_if_both_are_real(quote, real):
    assert evidence_found(quote, SOAP) is real


def test_a_second_complaint_in_a_conversation_stays(client, monkeypatch):
    talk = ("Doctor: What can I do for you?\nPatient: My big toe is red and swollen.\nDoctor: This is gout. I'll give you colchicine. What else?\n"
            "Patient: The room spins when I turn over in bed.\nDoctor: We'll refer you for that.")
    gout = one(["FA25.2Z"], evidence="This is gout", diagnosis="Gout")
    spins = one(["MB48.0Z"], evidence="The room spins when I turn over in bed", diagnosis="Vertigo")
    assert set(coded(client, monkeypatch, talk, gout, spins)) == {"FA25.2Z", "MB48.0Z"}


EAR = ("Doctor: What brings you in?\nPatient: My right ear has been painful for two days and I can't hear well from it.\n"
       "Doctor: Any discharge, or swimming recently?\nPatient: No swimming. I had a cold last week.\n"
       "Doctor: The eardrum is red and bulging. This is an acute middle ear infection, acute otitis media. "
       "I'll give you amoxicillin and something for the pain.")
OTITIS = one(["AB00"], evidence="This is an acute middle ear infection, acute otitis media", diagnosis="Acute otitis media")


@pytest.mark.parametrize("code,quote", [("AB70.2", "My right ear has been painful for two days"),      # WHO keeps ear pain with the ear diseases
                                        ("MG30.Z", "painful for two days")])
def test_a_complaint_the_doctor_then_explains_is_dropped(client, monkeypatch, code, quote):
    assert json.dumps(EAR)[1:-1] in PAGE
    assert set(coded(client, monkeypatch, EAR, OTITIS, one([code], evidence=quote, diagnosis="Pain"))) == {"AB00"}


def test_pain_elsewhere_in_the_body_is_not_explained_away(client, monkeypatch):
    """Not a symptom code of the ear, so an ear infection says nothing about it."""
    limb = one(["FB56.4"], evidence="My left calf has been painful too", diagnosis="Pain in limb")
    note = EAR.replace("Doctor: Any", "Patient: My left calf has been painful too.\nDoctor: Any")
    assert set(coded(client, monkeypatch, note, OTITIS, limb)) == {"AB00", "FB56.4"}


def test_a_second_diagnosis_of_the_same_kind_stays(client, monkeypatch):
    text = "A: Hypertension, above target.\nS: Also the leg is swollen, clot in the calf vein on the scan."
    clot = one(["BD71.4"], evidence="clot in the calf vein on the scan", diagnosis="Deep vein thrombosis")
    assert set(coded(client, monkeypatch, text, BP, clot)) == {"BA00.Z", "BD71.4"}


SWAHILI = ("Mgonjwa wa miaka 30 ana homa, kikohozi cha wiki tatu, kutokwa jasho usiku na kupungua uzito. Makohozi: AFB positive.\n"
           "Utambuzi: kifua kikuu cha mapafu.\nMpango: kuanza dawa za TB, kupima VVU.")
TB = one(["1B10.0"], evidence="Makohozi: AFB positive. Utambuzi: kifua kikuu cha mapafu", diagnosis="Pulmonary tuberculosis")


def test_a_test_that_is_only_planned_is_no_diagnosis(client, monkeypatch):
    """ "kupima VVU" is "test for HIV". The real AI made it HIV disease."""
    assert json.dumps(SWAHILI)[1:-1] in PAGE
    hiv = one(["1C60.Z"], evidence="kupima VVU", diagnosis="HIV disease associated with tuberculosis")
    assert set(coded(client, monkeypatch, SWAHILI, TB, hiv)) == {"1B10.0"}


@pytest.mark.parametrize("quote", ["HIV test today", "screen for diabetes", "test for malaria sent", "एचआईवी जांच", "dépistage du VIH",
                                   "prueba de VIH", "rastreio de HIV", "فحص الملاريا", "HIV-Test geplant", "flu jab given",
                                   "Father had a heart attack"])
def test_planned_tests_vaccines_and_relatives_in_any_language(client, monkeypatch, quote):
    extra = one(["1C62.Z"], evidence=quote, diagnosis="Something the note only names")
    assert set(coded(client, monkeypatch, f"A: Hypertension, above target.\nP: Losartan. {quote}.", BP, extra)) == {"BA00.Z"}


@pytest.mark.parametrize("quote", ["The hearing test shows a loss on both sides", "tested positive for the virus", "एचआईवी जांच पॉजिटिव",
                                   "VVU positive", "Low mood for weeks, blood tests sent", "Normal pressure hydrocephalus on the scan"])
def test_a_result_of_a_test_does_count(client, monkeypatch, quote):
    extra = one(["1C62.Z"], evidence=quote, diagnosis="Something the note does say")
    assert "1C62.Z" in coded(client, monkeypatch, f"A: Hypertension, above target.\nO: {quote}.", BP, extra)


@pytest.mark.parametrize("text,absent", [("Utambuzi: malaria.\nMpango: dawa za malaria, kupima VVU.", "1C62"),
                                         ("निदान: मलेरिया.\nयोजना: एचआईवी जांच.", "1C62")])
def test_the_search_skips_planned_tests_in_other_languages(client, text, absent):
    assert not any(x["codes"][0]["code"].startswith(absent) for x in post(client, text).json()["conditions"])
