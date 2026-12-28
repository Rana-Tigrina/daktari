"""The scoring itself has to be right, or every number in the README is wrong."""
import sys

from helpers import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import dropped, interval, score  # noqa: E402

ROWS = [{"id": "a", "gold": ["X"]}, {"id": "b", "gold": ["Y", "Z"]}, {"id": "c", "gold": ["Q"]}, {"id": "d", "gold": ["R"]}]
OUT = [{"codes": ["X", "B", "C"], "list": ["X"]}, {"codes": ["B", "Z"], "list": ["B", "Z"]},
       {"codes": [], "list": ["Q"]}, {"codes": ["B"], "list": ["B"]}]


def test_score_counts_first_top3_list_and_refusals():
    s = score(ROWS, OUT)
    assert (s["notes"], s["first"], s["top3"], s["listed"], s["no_code"]) == (4, 1, 2, 3, 1)


def test_interval_matches_a_known_wilson_value():
    lo, hi = interval(71, 125)
    assert round(lo, 2) == 0.48 and round(hi, 2) == 0.65
    assert interval(0, 0) == (0.0, 0.0)


def test_a_drop_is_caught_and_noise_is_not():
    base = {"dev": {"notes": 60, "first": 43, "top3": 55}}
    assert dropped({"dev": {"notes": 60, "first": 41, "top3": 55}}, base, slack=2) == []
    assert dropped({"dev": {"notes": 60, "first": 40, "top3": 55}}, base, slack=2) == ["dev: first 43 -> 40"]


def test_no_condition_set_is_scored_the_other_way_round():
    s = score([{"id": "n", "gold": []}] * 2, [{"codes": [], "list": []}, {"codes": ["X"], "list": []}])
    assert s["first"] == 1 and s["no_code"] == 1
