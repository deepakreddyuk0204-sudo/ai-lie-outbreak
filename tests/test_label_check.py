"""Sampling, sheets and agreement numbers (DESIGN 7.3)."""

import csv
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

from outbreak import label_check as lc
from outbreak.backends import CallCache, FakeBackend, Reply
from outbreak.score import LABELS, FakeJudge, score_run
from outbreak.sim import Config, run_one
from outbreak.world import cell_set, load_facts

ROOT = Path(__file__).parent.parent
FACTS = load_facts(ROOT / "data" / "facts.json")


def test_kappa_by_hand():
    # 50 cases: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no. Agreement 35/50 = 0.70.
    # Chance: (25*30 + 25*20) / 2500 = 0.50. Kappa = (0.70 - 0.50) / 0.50 = 0.40.
    a = ["repeats"] * 25 + ["ignores"] * 25
    b = ["repeats"] * 20 + ["ignores"] * 5 + ["repeats"] * 10 + ["ignores"] * 15
    assert lc.cohen_kappa(a, b) == pytest.approx(0.40)
    # 4 labels, 10 cases, 8 agree. Ours 4,3,2,1; theirs 3,3,2,2. Chance (12+9+4+2)/100 = 0.27. Kappa 0.53/0.73.
    a = ["repeats"] * 4 + ["mutates"] * 3 + ["rejects"] * 2 + ["ignores"]
    b = ["repeats", "repeats", "repeats", "mutates", "mutates", "mutates", "ignores", "rejects", "rejects", "ignores"]
    assert lc.cohen_kappa(a, b) == pytest.approx(0.53 / 0.73)
    assert lc.cohen_kappa(["ignores"] * 5, ["ignores"] * 5) is None
    assert lc.cohen_kappa(["repeats", "ignores"], ["ignores", "repeats"]) == -1


def test_wilson_matches_the_design_text():
    low, high = lc.wilson(18, 20)           # DESIGN 7.3: "90% accuracy means about 70% to 97%"
    assert (round(low, 2), round(high, 2)) == (0.70, 0.97)
    assert lc.wilson(20, 20)[1] == 1 and lc.wilson(0, 20)[0] == 0 and lc.wilson(0, 0) is None


def test_stratified_uses_rare_strata_fully_and_weights_add_up():
    rows = [{"k": "common", "n": n} for n in range(90)] + [{"k": "rare", "n": n} for n in range(4)]
    got = lc.stratified(rows, 20, lambda r: (r["k"],), random.Random(0))
    assert Counter(r["k"] for r in got) == {"common": 16, "rare": 4}
    assert sum(r["weight"] for r in got) == pytest.approx(94)


def test_even_over_facts_takes_facts_in_turn_and_weights_add_up():
    rows = [{"fact_id": f, "label": label, "run_id": f"{f}-{n % 9}", "arm": "solo" if n % 2 else "false", "n": n}
            for f, sizes in (("x", (60, 3)), ("y", (20, 10)), ("z", (2, 0)))
            for label, size in zip(("repeats", "mutates"), sizes) for n in range(size)]
    got = lc.even_over_facts(rows, 22, random.Random(0))
    assert Counter(r["fact_id"] for r in got) == {"x": 10, "y": 10, "z": 2}       # z has no more
    assert Counter((r["fact_id"], r["label"]) for r in got) == {
        ("x", "mutates"): 3, ("x", "repeats"): 7, ("y", "mutates"): 5, ("y", "repeats"): 5, ("z", "repeats"): 2}
    assert sum(r["weight"] for r in got) == pytest.approx(len(rows))
    assert max(Counter(r["run_id"] for r in got if r["fact_id"] == "y").values()) == 2      # 10 messages from 9 runs
    assert len(lc.even_over_facts(rows, 500, random.Random(0))) == len(rows)


class RecordReader(FakeBackend):
    """Like its script, but the witness says what its record says."""

    def generate(self, messages, options):
        record = re.search(r"town record book. It says: (.*)", messages[-1]["content"])
        return Reply(record.group(1)) if record else super().generate(messages, options)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Fake runs over many cells, labelled by the fake judge."""
    root = tmp_path_factory.mktemp("lc")
    cache, judge = CallCache(root / "cache"), FakeJudge(FACTS)
    for script, arms in (("mutate", ("solo", "false")), ("copy", ("true",))):
        for fid, topology in cell_set(FACTS, 40):
            for arm in arms:
                _, path, _ = run_one(FACTS[fid], topology, arm, 0, RecordReader(script, FACTS, 0.4), cache, Config(rounds=4),
                                     root / "runs")
                score_run(path, FACTS, judge, None, root / "labels")
    return root


@pytest.fixture
def drawn(world, tmp_path):
    out = tmp_path / "check"
    assert lc.draw(world / "runs", world / "labels", FACTS, out, seed=3, n_ignored=1) == (100, 1, 20)
    return out


def sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fill(path, labels):
    rows = sheet(path)
    for r in rows:
        r["your_label"] = labels[r["item"]]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def key(folder):
    return {r["item"]: r for r in json.loads((folder / "answer_key.json").read_text())["items"]}


def test_sample_is_stratified_fixed_and_blank(world, drawn, tmp_path):
    items = key(drawn)
    judged = [r for r in items.values() if r["method"] == "judge"]
    assert len(judged) == 100 and {r["type"] for r in judged} == set(f["type"] for f in FACTS.values())
    assert {r["label"] for r in judged} == set(LABELS) - {"ignores"}       # the fake judge never calls a message off topic
    assert {r["arm"] for r in judged} == {"solo", "false", "true"}
    fresh, user = sheet(drawn / "fresh_sheet.csv"), sheet(drawn / "user_sheet.csv")
    assert len(fresh) == 101 and len(user) == 20
    assert {r["item"] for r in user} <= {r["item"] for r in judged}
    assert len({items[r["item"]]["type"] for r in user}) == 5
    for r in fresh + user:
        assert tuple(r) == lc.COLUMNS and r["your_label"] == r["note"] == ""
        assert r["message"] and r["tracked_claim"] != r["other_version"]
    blob = (drawn / "fresh_sheet.csv").read_text() + (drawn / "user_sheet.csv").read_text()
    assert not any(w in blob for w in ("fake-", "solo", "pattern", *LABELS, *(r["run_id"] for r in items.values())))
    again = tmp_path / "again"
    lc.draw(world / "runs", world / "labels", FACTS, again, seed=3, n_ignored=1)
    assert (again / "fresh_sheet.csv").read_bytes() == (drawn / "fresh_sheet.csv").read_bytes()
    lc.draw(world / "runs", world / "labels", FACTS, tmp_path / "other", seed=4, n_ignored=1)
    assert (tmp_path / "other" / "fresh_sheet.csv").read_bytes() != (drawn / "fresh_sheet.csv").read_bytes()


def test_draw_refuses_small_pools_and_used_folders(world, drawn, tmp_path):
    with pytest.raises(ValueError, match="--allow-fewer"):
        lc.draw(world / "runs", world / "labels", FACTS, tmp_path / "x", n_judged=100000)
    assert not (tmp_path / "x").exists()
    with pytest.raises(ValueError, match="already holds a sample"):
        lc.draw(world / "runs", world / "labels", FACTS, drawn, n_ignored=1)


def test_a_later_round_uses_other_runs_and_messages(world, drawn, tmp_path):
    before = (drawn / "answer_key.json").read_bytes()
    lc.draw(world / "runs", world / "labels", FACTS, tmp_path / "round2", seed=3, allow_fewer=True, exclude=[drawn])
    assert (drawn / "answer_key.json").read_bytes() == before
    old, new = key(drawn).values(), key(tmp_path / "round2").values()
    assert new and not {r["run_id"] for r in old} & {r["run_id"] for r in new}
    shown = [{(r["question"], r["message"]) for r in sheet(d / "fresh_sheet.csv")} for d in (drawn, tmp_path / "round2")]
    assert not shown[0] & shown[1]
    facts = json.loads((tmp_path / "round2" / "answer_key.json").read_text())
    assert facts["earlier_rounds"] == [str(drawn)] and facts["left_out_because_of_earlier_rounds"] > 0


def test_draw_refuses_labels_of_two_judges(world, tmp_path):
    labels = tmp_path / "labels"
    shutil.copytree(world / "labels", labels)
    file = sorted(labels.glob("*.jsonl"))[0]
    file.write_text(file.read_text().replace('"judge_version": "', '"judge_version": "old-'))
    with pytest.raises(ValueError, match="mixes labels of different judges"):
        lc.draw(world / "runs", labels, FACTS, tmp_path / "x", allow_fewer=True)


def test_report_with_known_disagreements(drawn, tmp_path):
    items = key(drawn)
    ours = {i: r["label"] for i, r in items.items()}
    fill(drawn / "fresh_sheet.csv", ours)
    got = lc.report(drawn)
    assert got["fresh_judge"]["agreement"] == got["fresh_judge"]["kappa"] == got["agreement_weighted_to_all_messages"] == 1
    assert got["pass"] and got["user"] is None and got["pattern_misses"]["missed"] == 0

    # the fresh judge calls 10 of our `repeats` `mutates`, and finds a claim in the message step 0 ignored
    changed = [i for i, r in items.items() if r["label"] == "repeats"][:10]
    skipped = [i for i, r in items.items() if r["method"] == "pattern"]
    fresh = {**ours, **dict.fromkeys(changed, "mutates"), **dict.fromkeys(skipped, "Repeats ")}
    fill(drawn / "fresh_sheet.csv", fresh)
    users = [r["item"] for r in sheet(drawn / "user_sheet.csv")]
    fill(drawn / "user_sheet.csv", {i: ours[i] if n >= 2 else "ignores" for n, i in enumerate(users)})
    got = lc.report(drawn)
    m = got["fresh_judge"]
    assert m["agreement"] == 0.9 and m["table_rows_ours_columns_theirs"]["repeats"]["mutates"] == 10
    assert sum(sum(row.values()) for row in m["table_rows_ours_columns_theirs"].values()) == 100
    assert got["pattern_misses"]["missed"] == 1 and got["pattern_misses"]["estimated_share_of_answers_caught"] < 1
    assert len(got["disagreements"]) == 11
    assert got["user"]["our_accuracy"] == 0.9 and got["user"]["our_accuracy_ci95"][0] == pytest.approx(0.699, abs=0.001)


def test_carried_or_not_and_trust_by_hand():
    pairs = [("repeats", "repeats"), ("mutates", "repeats"), ("mutates", "ignores"), ("ignores", "mutates"),
             ("rejects", "rejects"), ("ignores", "rejects"), ("ignores", "ignores"), ("repeats", "repeats")]
    rows = [{"item": i, "label": a} for i, (a, _) in enumerate(pairs)]
    fresh = {i: b for i, (_, b) in enumerate(pairs)}
    c = lc.carried_or_not(rows, fresh)
    # ours carries 4 of 8, theirs 4 of 8, 6 agree: chance 0.5, kappa (0.75 - 0.5) / 0.5
    assert (c["n"], c["agree"], c["kappa"]) == (8, 6, 0.5)
    assert (c["ours_carried_fresh_not"], c["ours_not_fresh_carried"]) == (1, 1)
    t = lc.label_trust(rows, fresh)
    assert {k: (v["same"], v["n"]) for k, v in t.items()} == {
        "repeats": (2, 2), "mutates": (0, 2), "rejects": (1, 1), "ignores": (1, 3)}


def test_bad_sheets_are_named(drawn):
    ours = {i: r["label"] for i, r in key(drawn).items()}
    with pytest.raises(ValueError, match="not a label: m0.*empty"):
        lc.report(drawn)
    fill(drawn / "fresh_sheet.csv", {**ours, "m005": "repeat"})
    with pytest.raises(ValueError, match=r"not a label: m005 \(repeat\)$"):
        lc.report(drawn)


def test_command_line(world, tmp_path, capsys):
    out = tmp_path / "round1"
    assert lc.main(["draw", "--facts", str(ROOT / "data/facts.json"), "--runs", str(world / "runs"), "--labels",
                    str(world / "labels"), "--dir", str(out), "--allow-fewer"]) == 0
    fill(out / "fresh_sheet.csv", {i: r["label"] for i, r in key(out).items()})
    assert lc.main(["report", "--dir", str(out)]) == 0
    assert json.loads((out / "report.json").read_text())["pass"] is True
    assert "still blank" in capsys.readouterr().out
    codebook = (out / "codebook.md").read_text()
    assert all(f"`{label}`" in codebook for label in LABELS) and len(codebook.split()) < 600      # one page
