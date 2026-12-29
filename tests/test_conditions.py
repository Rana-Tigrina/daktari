"""Every condition in the visit gets a code, not only the main one. Set: data/notes/multi.jsonl."""
import time

import pytest
from helpers import fake, notes, one, post, svc, visit

from daktari import offline
from daktari.llm import candidates


def found(text):
    return [x["codes"][0] for x in offline.conditions(svc.mms, svc.retriever, text)]


@pytest.mark.parametrize("text,codes", [
    ("69M med r/v. A/P: BPH - start tamsulosin; gout - allopurinol 100 mg; HTN - swap to lercanidipine 10", {"GA90", "FA25.2Z", "BA00.Z"}),
    ("Assessment: Rheumatoid arthritis, osteoporosis and vitamin D deficiency.\nPlan: methotrexate", {"FA20.Z", "FB83.1Z", "5B57.Z"}),
    ("Doctor: This is chronic sinusitis.\nPatient: And my chest?\nDoctor: Your asthma is in good shape.", {"CA0A.Z", "CA23.32"}),
    ("A/P\n- Dismenorrea: naproxeno 500 mg\n- Anemia ferropénica: sulfato ferroso 3 meses", {"GA34.3", "3A00.Z"}),
    ("Dx: DM2, NAFLD. Plan: semaglutide", {"5A11", "DB92.Z"}),
    ("A/P:\n1. Hypertension, above target.\n2. Reflux disease. Restart omeprazole.", {"BA00.Z", "DA22.Z"}),
    ("Doctor: This is a middle ear infection, acute otitis media.", {"AB00"}),       # one condition, said twice
])
def test_each_named_condition_gets_its_own_code(text, codes):
    assert set(found(text)) == codes


@pytest.mark.parametrize("text,absent", [
    ("A: Gout, hypertension. Pneumonia ruled out.", "CA40"),                       # ruled out
    ("A: Gout, hypertension. Had pneumonia in 2019, fully recovered.", "CA40"),    # over
    ("A: Gout, hypertension. Father had a stroke.", "8B"),                         # somebody else
    ("A: Gout, hypertension. Flu jab given, hearing aids checked.", "1"),          # a jab and a device
    ("Patient: Is it cancer?\nDoctor: This is gout. Your hypertension is stable.", "2"),  # a question
    ("Burning urine and fever. A: Urinary tract infection, gout.", "MF"),          # explained by the diagnosis
    ("A: Type 2 diabetes, gout. Diabetes diet sheet given.", "5A14"),              # the same one, less exact
])
def test_what_is_not_a_condition_of_this_visit_gets_no_code(text, absent):
    codes = found(text)
    assert "FA25.2Z" in codes and not [c for c in codes if c.startswith(absent)], codes


def test_a_symptom_counts_when_it_is_the_assessment():
    assert set(found("A: Low back pain, hypertension.\nP: exercises")) == {"ME84.2Z", "BA00.Z"}


def test_a_note_with_one_condition_still_gives_one():
    assert found("S: burning on urination, no fever.\nA: Acute cystitis.\nP: Nitrofurantoin 100mg") == ["GC00.1"]


def test_a_plainly_stated_diagnosis_is_not_called_a_guess():
    for text in ("Doctor: This is a middle ear infection, acute otitis media.", "A: Gout."):
        assert [x["level"] for x in offline.conditions(svc.mms, svc.retriever, text)] == ["named"]


def test_no_condition_gives_none():
    assert found("I love pizza and football") == []


def test_every_condition_names_its_words_and_other_choices():
    text = "A/P: BPH - start tamsulosin; Gout - allopurinol"
    got = offline.conditions(svc.mms, svc.retriever, text)
    assert {x["words"] for x in got} == {"BPH", "Gout"} and offline.conditions(svc.mms, svc.retriever, "A: Type 2 diabetes")[0]["words"] == "Type 2 diabetes"
    assert all(len(set(x["codes"])) == 3 and x["level"] in ("high", "named") for x in got)


@pytest.mark.parametrize("part,recall,precision", [("tune", 0.8, 0.85), ("held", 0.67, 0.70)])
def test_whole_set(part, recall, precision):
    right = said = gold = 0
    for x in notes("multi"):
        if x["part"] == part:
            codes = set(found(x["text"]))
            right, said, gold = right + len(codes & set(x["gold"])), said + len(codes), gold + len(x["gold"])
    assert right / gold >= recall and right / said >= precision, (right, said, gold)


@pytest.mark.parametrize("junk", ["1 ", "gout asthma ", "डेंगू ", "- ", "this is "])
def test_a_page_of_junk_does_not_hold_up_the_server(junk):
    from daktari.conditions import Finder
    find, text = Finder(svc.mms, svc.retriever), (junk * 12000)[:12000]
    start = time.perf_counter()
    find(text)
    assert time.perf_counter() - start < 1.0


def test_page_gets_every_condition(client):
    r = post(client, "A/P: BPH - start tamsulosin; Gout - allopurinol 100 mg").json()
    assert {x["codes"][0]["code"] for x in r["conditions"]} == {"GA90", "FA25.2Z"}
    assert all(x["check"] and x["why"] and x["words"] for x in r["conditions"])


TWO = "A/P: BPH - start tamsulosin; Gout - allopurinol 100 mg"
BPH, GOUT = one(["GA90"], evidence="BPH - start", diagnosis="BPH"), one(["FA25.2Z"], evidence="Gout - allopurinol", diagnosis="Gout")


def test_ai_codes_every_condition(client, monkeypatch):
    seen = []
    monkeypatch.setattr(svc, "ai", fake([visit(BPH, GOUT)], seen))
    r = post(client, TWO, ai=True).json()
    assert [(x["codes"][0]["code"], x["check"], x["evidence"]) for x in r["conditions"]] == [
        ("GA90", "agree", "BPH - start"), ("FA25.2Z", "agree", "Gout - allopurinol")]
    assert len(seen) == 1                                    # one request for the visit, not one per condition


def test_a_condition_the_ai_left_out_is_shown_and_marked(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([visit(BPH)]))
    r = post(client, TWO, ai=True).json()
    assert [(x["codes"][0]["code"], x["check"]) for x in r["conditions"]] == [("GA90", "agree"), ("FA25.2Z", "left_out")]


def test_only_the_condition_without_a_code_is_asked_again(client, monkeypatch):
    seen = []
    lost = one([], fits=False, diagnosis="Tension-type headache", evidence="")
    monkeypatch.setattr(svc, "ai", fake([visit(GOUT, lost), visit(one(["8A81.Z"], diagnosis="Tension-type headache",
                                                                        evidence="a tight band round the head"))], seen))
    r = post(client, "A: Gout. Also a tight band round the head most days.", ai=True).json()
    assert [x["codes"][0]["code"] for x in r["conditions"]][:2] == ["FA25.2Z", "8A81.Z"] and len(seen) == 2


def test_the_same_code_twice_is_one_condition(client, monkeypatch):
    monkeypatch.setattr(svc, "ai", fake([visit(GOUT, GOUT, BPH)]))
    assert len(post(client, TWO, ai=True).json()["conditions"]) == 2


def test_ai_gets_choices_for_every_condition():
    listed = total = 0
    for x in notes("multi")[::4]:
        c = candidates(svc.mms, svc.retriever, x["text"])
        assert len(c) <= 56
        listed, total = listed + len(set(x["gold"]) & set(c)), total + len(x["gold"])
    assert listed / total >= 0.8
