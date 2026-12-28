"""The box where a coder looks for another code."""
import pytest
from helpers import svc


def find(client, q):
    return client.post("/api/search", json={"q": q})


@pytest.mark.parametrize("q,code", [
    ("BA00", "BA00.Z"), ("ba00.z", "BA00.Z"), ("GC08", "GC08.Z"),          # a code, or the start of one
    ("high blood pressure", "BA00.Z"), ("gota", "FA25.2Z"), ("knee osteoarthritis", "FA01.Z")])
def test_finds_by_code_or_by_words(client, q, code):
    r = find(client, q).json()["codes"]
    assert code in [c["code"] for c in r] and len(r) <= 12
    assert all(c["title"] == svc.mms.title(c["code"]) and c["browser"].startswith("https://icd.who.int/") for c in r)


def test_nothing_found_is_an_empty_list(client):
    assert find(client, "zzzzqqq").json() == {"codes": []}


@pytest.mark.parametrize("body,status", [({"q": ""}, 422), ({"q": "x" * 101}, 422), ({"q": 5}, 400), ({}, 400)])
def test_bad_searches_are_refused(client, body, status):
    assert client.post("/api/search", json=body).status_code == status


def test_only_codes_that_can_be_used_are_offered(client):
    assert all(svc.mms.is_leaf(c["code"]) for c in find(client, "CA2").json()["codes"])
