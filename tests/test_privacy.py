"""What must be gone before a note leaves for the AI company, and what must stay. All invented."""
import pytest
from helpers import ans, fake, post, svc

from daktari.redact import redact

GONE = [  # text, words that must not survive
    ("Patient: John Smith, 45M\nA: gout", "John Smith"), ("Patient: Rahul, 45M. Gout", "Rahul"),
    ("Name of patient: Rahul Verma\nA: gout", "Rahul Verma"), ("Name - Rahul\nA: gout", "Rahul"),
    ("Pt name: Amina Yusuf", "Amina Yusuf"), ("Full name: Li Wei", "Li Wei"), ("Name: jane wanjiru", "jane wanjiru"),
    ("Pt Rahul Verma came with gout", "Rahul Verma"), ("John Smith is a 45 year old man with gout", "John Smith"),
    ("Mary-Anne O'Brien, 62F, gout", "Mary Anne O'Brien"), ("Mrs Achieng Otieno has gout", "Achieng Otieno"),
    ("mr smith has gout", "smith"), ("Dr. Mary Jones reviewed", "Mary Jones"), ("Seen by Dr Okafor today", "Okafor"),
    ("Consultant: Priya Nair", "Priya Nair"), ("Mother: Sunita Devi, phone given", "Sunita Devi"),
    ("Next of kin: Peter Kamau", "Peter Kamau"), ("Nombre: Juan Perez", "Juan Perez"), ("Nom : Claire Dubois", "Claire Dubois"),
    ("Patientin: Anna Keller, 50 J.", "Anna Keller"), ("Nome: Joao Silva", "Joao Silva"), ("Jina: Baraka Juma", "Baraka Juma"),
    ("born 12/03/1980", "12/03/1980"), ("DOB: 12 March 1980", "1980"), ("Date of birth 1980-03-12", "1980-03-12"),
    ("Ph: 98765-43210", "98765 43210"), ("Tel (020) 7946 0958", "7946 0958"), ("call +254 712 345 678", "712 345 678"),
    ("a.b@example.com", "example.com"), ("see https://example.com/p/9", "example.com"),
    ("Aadhaar 1234 5678 9012", "1234 5678 9012"), ("ABHA 12-3456-7890-1234", "3456 7890"), ("PAN ABCDE1234F", "ABCDE1234F"),
    ("MRN 12345678", "12345678"), ("UHID: KA/2024/00123", "00123"), ("NHS number 943 476 5919", "943 476 5919"),
    ("SSN 123-45-6789", "123 45 6789"), ("Hospital no. A-99812", "99812"), ("Passport N1234567", "N1234567"),
    ("Lives at 12 MG Road, Pune 411001. Has gout", "MG Road Pune 411001"), ("Address: 4 Hill St, Leeds LS1 4DY\nA: gout", "Hill Leeds"),
]
STAYS = [
    "BP 118/76, T 38.9, Coartem 80/480 BD x3/7, Hb 13.4, MS relapse, id reaction on hands, 2026-12-01",
    "Doctor: Any fever?\nPatient: Yes, since Monday.\nDoctor: This is Graves disease.\nPatient: Okay, thank you.",
    "Patient: No swimming. I had a cold last week.", "Patient: Doctor, I think it's my thyroid.",
    "Mother: She has had a fever since Tuesday.", "Dx: Crohn's disease, on Humira. Bell's palsy in 2019.",
    "Patient has Type 2 Diabetes Mellitus and Parkinson Disease", "A: Uncomplicated falciparum malaria. P: Coartem",
    "Pt Alert and oriented. Pt Denies pain.", "PAN CT head normal", "miss doses of insulin, ms on interferon",
    "Doctor : Bonjour. Patiente : Ça va à peu près.", "Rahul's sign", "Seen by dr yesterday for gout, 45M",
    "Doctor: Guten Morgen.\nPatient: Guten Morgen, Herr Doktor.\nDoctor: Fieber?\nPatient: Keine Schmerzen, kein Fieber.",
    "He came to my old address. I have a new job.", "Hodgkin Lymphoma, 45M", "Acute Gout, 55M", "Type 2 Diabetes, 60F on metformin",
]


@pytest.mark.parametrize("text,secret", GONE)
def test_identifier_is_removed(text, secret):
    out = redact(text)
    assert not [w for w in secret.split() if w in out], out
    assert ("gout" in text) == ("gout" in out)


@pytest.mark.parametrize("text", STAYS)
def test_clinical_words_stay(text):
    assert redact(text) == text


def test_a_name_found_once_is_removed_everywhere():
    out = redact("Patient: John Smith, 45M\nS: John says the toe hurts. Mr Smith has gout.")
    assert "John" not in out and "Smith" not in out and "toe hurts" in out


def test_preview_shows_exactly_what_the_ai_receives(client, monkeypatch):
    note = "Patient: John Smith, 45M\nA: Acute cystitis."
    shown = client.post("/api/preview", json={"text": note}).json()["text"]
    seen = []
    monkeypatch.setattr(svc, "ai", fake([ans([], fits=True)] * 2, seen))
    post(client, note, ai=True)
    assert "Smith" not in shown and shown in seen[0]["messages"][1]["content"]
