"""How a note is read: what is denied is dropped, what is present stays, and nothing is cut in silence."""
import pytest
from helpers import post

from daktari.llm import clip, evidence_found
from daktari.text import _words, clean

CASES = [  # note, words that must stay, words that must go
    ("No fever, cough, or vomiting.", "", "fever cough vomiting"),
    ("Patient denies fever, chills, chest pain, or shortness of breath. Has knee pain.", "knee", "fever chills chest breath"),
    ("Denies chest pain, palpitations. Reports ankle swelling.", "ankle", "chest palpitations"),
    ("Denies fever but has a cough", "cough", "fever"),
    ("No fever, no cough. A: Asthma", "asthma", "fever cough"),
    ("No fever, cough x3/7", "cough", "fever"),
    ("No fever, has a cough and runny nose", "cough nose", "fever"),
    ("No history of asthma. Eczema on hands", "eczema", "asthma"),
    ("Without rash or joint pain. Sore throat.", "throat", "rash joint"),
    ("Negative for malaria. Viral infection.", "viral", "malaria"),
    ("Chest clear, no wheeze or crackles, throat red", "throat", "wheeze crackles"),
    ("Pneumonia ruled out. Costochondritis.", "costochondritis", "pneumonia"),
    ("Malaria excluded. Viral URTI.", "viral", "malaria"),
    ("Malaria and typhoid have been ruled out, likely viral fever", "viral", "malaria typhoid"),
    ("Appendicitis unlikely. Gastroenteritis.", "gastroenteritis", "appendicitis"),
    ("DVT was excluded; cellulitis of the leg", "cellulitis", "dvt"),
    ("Ruled out pneumonia. Acute bronchitis.", "bronchitis", "pneumonia"),
    ("r/o malaria, dengue NS1 positive", "dengue", "malaria"),
    ("Not improving. Severe headache.", "headache", ""),
    ("No relief with paracetamol for migraine", "migraine", ""),
    ("He could not sleep because of severe itching", "itching", ""),
    ("No change in his psoriasis", "psoriasis", ""),
    ("Without treatment his epilepsy worsened", "epilepsy", ""),
    ("No improvement in low back pain", "back", ""),
    ("Not able to walk, hip fracture", "hip fracture", ""),
    ("Asthma not controlled", "asthma", ""),
    ("No longer coughing, eczema persists", "eczema", "coughing"),
    ("No known drug allergies. Eczema", "eczema", ""),
    ("No, I have had chest pain since Monday", "chest pain", ""),
    ("Cause not known, gout suspected", "gout", ""),
    ("Pas de fièvre, toux ou vomissements. Mal de gorge", "gorge", "fievre toux vomissements"),
    ("Nie fièvre et frissons. Douleur du genou", "genou", "fievre frissons"),
    ("Sans éruption. Otite moyenne aiguë", "otite", "eruption"),
    ("Aucune douleur thoracique mais toux", "toux", "thoracique"),
    ("Absence de fièvre. Angine", "angine", "fievre"),
    ("Niega fiebre, tos o dolor torácico. Dolor de rodilla", "rodilla", "fiebre tos toracico"),
    ("Sin fiebre. Otitis media", "otitis", "fiebre"),
    ("No presenta fiebre pero tiene tos", "tos", "fiebre"),
    ("Neumonía descartada. Bronquitis aguda", "bronquitis", "neumonia"),
    ("Nega febre, tosse ou dispneia. Dor no joelho", "joelho", "febre tosse dispneia"),
    ("Dor no peito e febre", "peito febre", ""),
    ("Lesão no joelho com dor há 2 dias", "joelho", ""),
    ("Não tem febre. Dor de garganta", "garganta", "febre"),
    ("Sem febre. Otite média", "otite", "febre"),
    ("Pneumonia descartada. Bronquite aguda", "bronquite", "pneumonia"),
    ("Kein Fieber, Husten oder Schnupfen. Knieschmerzen", "knieschmerzen", "fieber husten schnupfen"),
    ("Keine Atemnot, aber Husten", "husten", "atemnot"),
    ("Ohne Ausschlag. Halsschmerzen", "halsschmerzen", "ausschlag"),
    ("Verneint Fieber. Gicht", "gicht", "fieber"),
    ("Pneumonie ausgeschlossen. Akute Bronchitis", "bronchitis", "pneumonie"),
    ("لا يوجد حمى. التهاب اللوزتين", "اللوزتين", "حمى"),
    ("ينفي الصداع. التهاب المثانة", "المثانة", "الصداع"),
    ("بدون حمى. نقرس", "نقرس", "حمى"),
    ("बुखार नहीं है। गले में दर्द", "गले", "बुखार"),
    ("कोई उल्टी नहीं, खांसी है", "खांसी", "उल्टी"),
    ("Hakuna homa. Kikohozi kikavu", "cough", "fever"),
    ("Hakuna kutapika lakini ana homa", "fever", "vomiting"),
    ("Migraine without aura", "migraine", "aura"),
    ("Doctor: Any fever?\nPatient: No.\nDoctor: This is tonsillitis.", "tonsillitis", "fever"),
    ("Doctor: Any fever or cough?\nPatient: No, none of that. My knee hurts.", "knee", "fever cough"),
    ("Doctor: Do you have a cough?\nPatient: Yes, for a week.", "cough", ""),
]


@pytest.mark.parametrize("note,stay,go", CASES)
def test_denied_findings_are_dropped(note, stay, go):
    from daktari.text import fold
    kept = clean(note)
    assert all(fold(w) in kept for w in stay.split()), kept
    assert not [w for w in go.split() if fold(w) in kept], kept


def test_hindi_words_stay_whole():
    assert len(_words("बुखार और खांसी", True)) == 3


def test_a_quote_from_a_denied_finding_is_not_evidence():
    assert not evidence_found("chest pain", "No chest pain. Has gout")
    assert not evidence_found("diabetes mellitus", "Denies diabetes mellitus")
    assert evidence_found("gout", "No chest pain. Has gout") is False  # one short word proves little
    assert evidence_found("knee pain", "Denies chest pain. Has knee pain.")
    assert evidence_found("no fever, acute cystitis", "S: no fever, acute cystitis")


LONG = "He sleeps well and walks daily. " * 90 + "\nA: Acute gout of the right big toe.\nP: " + "Rest and drink water. " * 130


def test_a_long_note_keeps_its_diagnosis_when_shortened():
    short = clip(LONG)
    assert len(LONG) > 5000 and len(short) <= 5100 and "Acute gout of the right big toe" in short


def test_the_reader_is_told_when_the_ai_saw_a_shortened_note(client):
    assert client.post("/api/preview", json={"text": LONG}).json()["cut"] is True
    assert client.post("/api/preview", json={"text": "A: Acute gout of the toe"}).json()["cut"] is False


def test_a_long_file_says_it_was_cut(client):
    r = client.post("/api/extract", content=("A: gout. " * 2000).encode()).json()
    assert r["cut"] is True and len(r["text"]) == 12_000
    assert client.post("/api/extract", content=b"A: gout").json()["cut"] is False


def test_ruled_out_condition_is_not_the_answer(client):
    r = post(client, "Chest pain, ECG normal, troponin negative. Pneumonia ruled out. Costochondritis.").json()
    assert not r["codes"][0]["code"].startswith("CA40")
