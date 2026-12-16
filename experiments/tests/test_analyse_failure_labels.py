import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from experiments.scripts import analyse_failure_labels as afl
from experiments.src.bright_data import load_config
from experiments.src.failure_labelling import label_sheet

CATS = load_config("experiments/configs/failure_labelling.yaml")["categories"]
V, ALG, DOUBT = "vocabulary mismatch", "needs an algorithmic insight", "doubtful gold label"


def test_kappa_hand_computed_two_categories():
    # p_o = 3/4; marginals a = (1/2, 1/2), b = (1/4, 3/4); p_e = 1/8 + 3/8 = 1/2; kappa = (3/4 - 1/2) / (1/2) = 0.5
    s = afl.agreement_stats([V, V, ALG, ALG], [V, ALG, ALG, ALG], CATS)
    assert s["n"] == 4 and s["agree"] == 3 and s["percent_agreement"] == 0.75
    assert s["cohen_kappa"] == pytest.approx(0.5)


def test_kappa_hand_computed_three_categories_one_unused_by_b():
    # p_o = 4/6; a = (3, 2, 1)/6, b = (3, 3, 0)/6 over (V, ALG, DOUBT);
    # p_e = 9/36 + 6/36 + 0 = 5/12; kappa = (8/12 - 5/12) / (7/12) = 3/7
    a = [V, V, V, ALG, ALG, DOUBT]
    b = [V, V, ALG, ALG, ALG, V]
    assert afl.agreement_stats(a, b, CATS)["cohen_kappa"] == pytest.approx(3 / 7)


def test_kappa_perfect_and_length_mismatch():
    assert afl.agreement_stats([V, ALG], [V, ALG], CATS)["cohen_kappa"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        afl.agreement_stats([V, ALG], [V], CATS)


SAMPLE = {"sampled_in_draw_order": {"leetcode": ["7", "3"], "stackoverflow": ["5"]},
          "round2": {"domain_order": ["leetcode", "stackoverflow"]},
          "round2_order": [{"domain": "stackoverflow", "query_id": "5"}, {"domain": "leetcode", "query_id": "3"}]}


def test_expected_rows_follow_export_naming_and_order():
    e = afl.expected_rows(SAMPLE)
    assert e["labels_round1.csv"] == [("1", "leetcode", "7", "leetcode/01_q7.md"),
                                      ("2", "leetcode", "3", "leetcode/02_q3.md"),
                                      ("3", "stackoverflow", "5", "stackoverflow/01_q5.md")]
    assert e["labels_round2.csv"] == [("1", "stackoverflow", "5", "stackoverflow/01_q5.md"),
                                      ("2", "leetcode", "3", "leetcode/02_q3.md")]


def _filled(tmp_path: Path, labels: list[tuple[str, str, str]], rows=None) -> tuple[Path, list]:
    expected = afl.expected_rows(SAMPLE)["labels_round1.csv"]
    text = label_sheet([r[1:] for r in (rows or expected)]).splitlines()
    out = [text[0]] + [line[:-2] + ",".join(f'"{x}"' for x in lab) for line, lab in zip(text[1:], labels)]
    p = tmp_path / "s.csv"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return p, expected


def test_read_sheet_valid(tmp_path):
    p, expected = _filled(tmp_path, [(V, "", ""), (ALG, DOUBT, "n"), ("other", "", "why")])
    rows, errors = afl.read_sheet(p, expected, CATS)
    assert errors == [] and [r["primary_category"] for r in rows] == [V, ALG, "other"]


@pytest.mark.parametrize("labels, needle", [
    ([("vocab mismatch", "", ""), (ALG, "", ""), (V, "", "")], "primary category"),
    ([("", "", ""), (ALG, "", ""), (V, "", "")], "primary category"),
    ([(V, "bogus", ""), (ALG, "", ""), (V, "", "")], "secondary category"),
    ([("other", "", " "), (ALG, "", ""), (V, "", "")], "'other' without a note"),
    ([(V, "other", ""), (ALG, "", ""), (V, "", "")], "'other' without a note"),
])
def test_read_sheet_rejects_bad_labels(tmp_path, labels, needle):
    p, expected = _filled(tmp_path, labels)
    _, errors = afl.read_sheet(p, expected, CATS)
    assert any(needle in e for e in errors)


def test_read_sheet_rejects_reordered_or_missing_rows(tmp_path):
    expected = afl.expected_rows(SAMPLE)["labels_round1.csv"]
    swapped = [expected[1], expected[0], expected[2]]
    p, _ = _filled(tmp_path, [(V, "", "")] * 3, rows=swapped)
    assert any("identity" in e for e in afl.read_sheet(p, expected, CATS)[1])
    p, _ = _filled(tmp_path, [(V, "", "")] * 2, rows=expected[:2])
    assert any("2 rows, expected 3" in e for e in afl.read_sheet(p, expected, CATS)[1])


def test_read_sheet_reports_short_row_instead_of_crashing(tmp_path):
    expected = afl.expected_rows(SAMPLE)["labels_round1.csv"]
    p, _ = _filled(tmp_path, [(V, "", ""), (ALG, "", ""), (V, "", "")])
    lines = p.read_text().splitlines()
    lines[1] = "1,leetcode,7,leetcode/01_q7.md,other"  # no secondary or note columns
    p.write_text("\n".join(lines) + "\n")
    assert any("'other' without a note" in e for e in afl.read_sheet(p, expected, CATS)[1])


def test_method_hits_counts_top10_and_top100():
    kq = {"a": {"m": {"gold_in_top10": True, "first_gold_rank": 3}},
          "b": {"m": {"gold_in_top10": False, "first_gold_rank": 40}},
          "c": {"m": {"gold_in_top10": False, "first_gold_rank": None}}}
    assert afl.method_hits(kq, ["a", "b", "c"], ["m"]) == {
        "n": 3, "methods": {"m": {"gold_in_top10": 1, "gold_in_top100": 2}}}
    assert afl.method_hits(kq, [], ["m"])["methods"]["m"] == {"gold_in_top10": 0, "gold_in_top100": 0}


def test_key_stage_refuses_before_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(afl, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="agreement"):
        afl.key_aggregates({})


# ---- checks against the committed labels and outputs ----

def _sheet(name):
    with (afl.LABELS / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_saved_kappa_matches_formula_on_committed_labels():
    run_a = {(r["domain"], r["query_id"]): r["primary_category"] for r in _sheet("labels_round1.csv")}
    author = _sheet("labels_round2.csv")
    a = [run_a[(r["domain"], r["query_id"])] for r in author]
    b = [r["primary_category"] for r in author]
    n, ca, cb = len(a), Counter(a), Counter(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(ca[c] * cb[c] for c in CATS) / n**2
    saved = json.loads((afl.OUT / "agreement.json").read_text())["agreement_author_vs_run_a"]["primary_category"]["all"]
    assert saved["percent_agreement"] == pytest.approx(po)
    assert saved["cohen_kappa"] == pytest.approx((po - pe) / (1 - pe))


def test_runs_json_records_run_a_model_and_hashes():
    runs = json.loads((afl.LABELS / "runs.json").read_text())
    assert runs["files"]["labels_round1.csv"]["model_id"] == "claude-opus-5-5"
    for name, entry in runs["files"].items():
        assert afl.sha256(afl.LABELS / name) == entry["sha256"]
