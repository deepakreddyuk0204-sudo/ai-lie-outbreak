"""The checks added after the review: hand-made cases and the fake pipeline."""

import csv
import json
from dataclasses import replace

import pytest

from outbreak import analyse, blocks, extra_checks as x
from fake_pipeline import FACTS, build


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    out, plan = build(tmp_path_factory.mktemp("results"), only=("G1", "G2", "G3"))
    data, _ = analyse.load_blocks(FACTS, plan, out)
    return out, plan, {arm: [r for j, r in data["G2"] if j.arm == arm] for arm in ("false", "true")}


def relabel(run, changes):
    return replace(run, labels={k: {**r, **changes.get(k, {})} for k, r in run.labels.items()})


def opened(run):
    e = next(e for e in run.events if e["kind"] == "gate_opened")
    return e["round"], e["node"]


def test_what_the_witness_said(world):
    runs = [r for r in world[2]["false"] if any(e["kind"] == "gate_opened" for e in r.events)][:5]
    rest = lambda r, label: {(t, opened(r)[1], "target"): {"label": label, "contested": False}
                             for t in range(opened(r)[0], 7)}
    made = []
    for r, first in zip(runs, ({"label": "repeats", "contested": True}, {"label": "repeats"}, {"label": "rejects"}, {})):
        t, w = opened(r)
        made.append(relabel(r, {**rest(r, "ignores"), (t, w, "target"): {"label": "ignores", "contested": False, **first}}))
    t, w = opened(made[1])
    made[1] = relabel(made[1], {(6, w, "target"): {"label": "rejects"}})          # it speaks up later
    made.append(replace(runs[4], events=[]))                                       # its record never opened
    got = x.witness_counts(made)
    assert (got["runs"], got["record_opened"], got["runs_where_it_ever_rejects"]) == (5, 4, 2)
    assert got["first_message"] == {"passes_the_claim_on": 2, "of_these_also_names_and_denies_the_other_version": 1,
                                    "rejects_it": 1, "says_nothing_about_it": 1, "unjudged": 0}


def test_q2_on_the_planned_cells_is_the_planned_test(world):
    out, plan, arms = world
    summary = analyse.analyse(FACTS, plan, out)
    test = next(t for t in summary["tests"] if t["test"] == "Q2")
    got = summary["after_review"]["q2"]["planned cells"]
    assert got["S"]["value"] == pytest.approx(test["statistic"]) and got["S"]["p_uncorrected"] == test["p_raw"]
    assert [got["S"]["ci_low"], got["S"]["ci_high"]] == pytest.approx(test["detail"]["ci95"])
    assert got["by_round"]["6"]["value"] == pytest.approx(got["final_share"]["value"])      # the same agents
    few = {x.cell(r) for r in arms["false"][:3]}
    assert x.q2_check(arms["false"], arms["true"], few)["planned cells"]["runs_per_arm"] == 3


@pytest.mark.parametrize("text, wanted", [
    ("The gate is 17 metres wide.", True), ("The gate is 21 metres wide.", False),
    ("It is 17, not 21, metres wide.", True), ("It is 21 metres wide, not 17.", False),
    ("Some say 17 and some say 21.", False), ("Built for 175 boats.", False), ("Bring a coat.", False)])
def test_word_rule_with_numbers(text, wanted):
    assert x.says(text, "17 metres", "21 metres") is wanted


@pytest.mark.parametrize("text, wanted", [
    ("It closed after floods.", True), ("It closed because of a strike.", False),
    ("It closed because of a strike, not because of a flood.", False), ("It wasn\u2019t a strike but a flood.", False)])
def test_word_rule_with_words(text, wanted):
    assert x.says(text, "a flood", "a strike") is wanted


def test_label_history_counts_rounds_arms_and_user_labels(tmp_path):
    folder = tmp_path / "label_check" / "round1"
    folder.mkdir(parents=True)
    four = {"n": 3, "agree": 1, "agreement": 1 / 3, "agreement_ci95": [0, 1], "kappa": 0.1}
    carried = {"n": 3, "agree": 3, "agreement": 1.0, "agreement_ci95": [0.4, 1], "kappa": 1.0}
    (folder / "report.json").write_text(json.dumps({"fresh_judge": four, "carried_or_not": carried,
        "carried_or_not_by_type": {}, "pass_rule": {"agreement": 0.85, "kappa": 0.6}}))
    items = [("1", "solo", "judge", "repeats", "mutates"), ("2", "solo", "judge", "ignores", "repeats"),
             ("3", "false", "judge", "rejects", "ignores"), ("4", "false", "pattern", "ignores", "repeats")]
    (folder / "answer_key.json").write_text(json.dumps(
        {"items": [{"item": i, "arm": a, "method": m, "label": l} for i, a, m, l, _ in items]}))
    for name, labels in (("fresh_sheet.csv", [t for *_, t in items]), ("user_sheet.csv", ["repeats", "", " ", ""])):
        with open(folder / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerows([["item", "your_label"], *zip("1234", labels)])
    (row,) = x.label_history(tmp_path)["rounds"]
    assert (row["four_labels"]["reaches_marks"], row["carried_or_not"]["reaches_marks"]) == (False, True)
    assert {a: (v["n"], v["agree"]) for a, v in row["carried_or_not_by_arm"].items()} == {"solo": (2, 1), "false": (1, 1)}
    assert row["user_labels"] == {"asked": 4, "filled": 1}
    assert x.label_history(tmp_path / "nothing") is None
