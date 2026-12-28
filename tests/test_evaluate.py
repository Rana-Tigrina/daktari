"""The scoring itself has to be right, or every number in the README is wrong."""
import sys

from helpers import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import dropped, interval, load, score  # noqa: E402

ROWS = [{"id": "a", "gold": ["X"]}, {"id": "b", "gold": ["Y", "Z"]}, {"id": "c", "gold": ["Q"]}, {"id": "d", "gold": ["R"]}]
OUT = [{"codes": ["X", "B", "C"], "all": ["X"], "list": ["X"]}, {"codes": ["B", "Z"], "all": ["B"], "list": ["B", "Z"]},
       {"codes": [], "all": [], "list": ["Q"]}, {"codes": ["B"], "all": ["B"], "list": ["B"]}]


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
    s = score([{"id": "n", "gold": []}] * 2, [{"codes": [], "all": [], "list": []}, {"codes": ["X"], "all": ["X"], "list": []}])
    assert s["first"] == 1 and s["no_code"] == 1


def test_several_conditions_are_counted_one_by_one():
    s = score([{"id": "m", "gold": ["X", "Y", "Z"], "part": "held"}],
              [{"codes": ["X"], "all": ["X", "Y", "Q", "Q"], "list": ["X", "Y"]}])
    assert (s["right"], s["said"], s["gold"], s["listed"]) == (2, 3, 3, 0)


def test_the_halves_of_multi_do_not_overlap():
    tune, held = ({x["id"] for x in load(f"multi-{part}")} for part in ("tune", "held"))
    assert len(tune) == len(held) == 32 and not tune & held


def test_the_coder_sees_no_labels_and_differences_are_listed(tmp_path):
    import csv

    from coder_check import make, picked, score as compare
    path, rows = tmp_path / "c.csv", picked()
    make(path)
    sheet = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    assert len(sheet) == 50 and {r["codes"] for r in sheet} == {""} and set(sheet[0]) == {"id", "note", "codes", "comment"}
    sheet[0]["codes"] = " ".join(rows[0]["gold"]).lower()
    sheet[1]["codes"] = f"{rows[1]['gold'][0]}, 1A00"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, sheet[0])
        w.writeheader()
        w.writerows(sheet)
    out = compare(path)
    assert out.startswith("2 notes checked") and "coder 1A00" in out and rows[0]["id"] not in out
