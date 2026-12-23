"""The fake pipeline with the real defence arms and the detector, for the two test files that check its results."""

import json

import pytest

from outbreak import analyse, blocks, detector_eval
from outbreak.metrics import gate_info, load_run
from conftest import FIXTURE
from fake_pipeline import FACTS, build
from synthetic import fixed_salt


def go(out, base, only=None):
    """Everything by the commands a user would run. Returns (out, plan, summary, detector results)."""
    out, plan = build(out, only=only, arms={}, g3_base=base)
    fixed_salt(out)
    args = ["--facts", str(FIXTURE), "--out", str(out)]
    assert detector_eval.main([*args, "--shuffles", "3", "--zero-shot", "fake"]) == 0
    assert analyse.main([*args, *(["--partial"] if only else [])]) == 0
    read = lambda name: json.loads((out / name).read_text(), parse_constant=pytest.fail)
    return out, plan, read("summary.json"), read("detector.json")


def entry(summary, **want):
    found = [e for e in summary["entries"] if all(e[k] == v for k, v in want.items())]
    assert len(found) == 1, (want, found)
    return found[0]


def runs(out, plan, block, arm):
    names = [blocks.job_run_id(j, plan) for j in blocks.block_jobs(block, FACTS, plan) if j.arm == arm]
    return {n.rsplit(f"_{arm}", 1)[0]: load_run(out / "runs" / f"{n}.jsonl", out / "labels" / f"{n}.jsonl") for n in names}


def check_defences(out, plan, summary, base_runs):
    """Q4 is filled in, and the logs show what the arms promise. Returns the runs per arm."""
    tests = {t["test"]: t for t in summary["tests"]}
    assert all(tests[t]["status"] == "done" and tests[t]["n"] == 20
               for t in ("Q3", "Q4 checker", "Q4 source_rule", "Q4 quarantine"))
    arms = {a: runs(out, plan, "G3", a) for a in blocks.DEFENCES} | {a: runs(out, plan, "G3C", a) for a in blocks.CONTROLS}
    assert {a: len(r) for a, r in arms.items()} == {**dict.fromkeys(blocks.DEFENCES, 40), **dict.fromkeys(blocks.CONTROLS, 20)}
    texts = lambda run, upto: [m["text"] for m in run.messages if m["round"] <= upto]
    for arm, same_until in (("checker", 1), ("placebo_checker", 1), ("quarantine", 2), ("random_quarantine", 2)):
        assert all(texts(r, same_until) == texts(base_runs[cell], same_until) for cell, r in arms[arm].items())
    count = lambda run, kind: sum(e["kind"] == kind for e in run.events)
    for cell, run in arms["random_quarantine"].items():
        twin = arms["quarantine"][cell]
        assert count(run, "quarantine_start") == count(twin, "quarantine_start") <= 1
        assert [h["cached"] for h in run.helpers] == [True]
    assert {len(r.helpers) for a in ("checker", "placebo_checker") for r in arms[a].values()} == {5}
    assert entry(summary, split="control", metric="cells_with_another_number_held_back")["value"] == 0
    for arm, calls in (("checker", 5), ("placebo_checker", 5), ("quarantine", 1), ("random_quarantine", 1), ("source_rule", 0)):
        assert entry(summary, dataset="defence", level=arm, metric="extra_calls_per_run")["value"] == calls
        for metric in ("lie_cut", "truth_lost"):
            e = entry(summary, dataset="defence", split="arm", level=arm, metric=metric)
            assert e["n"] == 20 and e["ci_low"] <= e["value"] <= e["ci_high"]
    held = {who: entry(summary, split="held back", level=f"quarantine: {who}")["value"]
            for who in ("seed", "witness", "other agent", "nobody")}
    assert sum(held.values()) == 40 and held["nobody"] < 40
    assert held == summary["defences"]["arms"]["quarantine"]["monitor_choices"]
    # the checker has the only file with the right answer, and in the fake world that settles it
    assert entry(summary, dataset="defence", split="arm", level="checker", metric="lie_cut")["value"] > 0.2
    assert entry(summary, split="difference", level="placebo_checker minus checker S (cut beyond control)")["value"] > 0.2
    assert entry(summary, split="arm", level="checker", metric="notes_sent_per_run")["value"] > 0
    assert entry(summary, split="arm", level="placebo_checker", metric="notes_sent_per_run")["value"] == 0
    # a helper's note no longer opens the record: gate_info refuses such a run, and the kind is gone
    kinds = {e["level"].split(": ")[1] for e in summary["entries"] if e["split"] == "gate opening"}
    assert kinds == {"early", "claim", "unknown"}
    for cell, run in arms["checker"].items():
        patterns = FACTS[run.start["fact_id"]]["slot_patterns"]["target"]
        assert gate_info(run, patterns) == gate_info(base_runs[cell], patterns)
    return arms


def check_detector(summary, detector):
    q3 = next(t for t in summary["tests"] if t["test"] == "Q3")
    assert set(q3["detail"]["against"]) == {"random_agent", "most_connected", "most_confident", "random_carrier",
                                            "most_connected_carrier"}
    main = {e["metric"]: e for e in summary["entries"] if (e["dataset"], e["split"]) == ("detector solo", "all")}
    assert main["accuracy: detector"]["value"] == pytest.approx(sum(detector["per_fact"]["detector"].values()) / 20)
    assert main["accuracy: random_agent"]["value"] == pytest.approx(0.2) == main["accuracy: most_connected"]["value"]
    # fake agents all write the same words, so nothing can be told apart and nothing may be claimed
    assert q3["p_raw"] > 0.05 and main["accuracy: detector"]["value"] < 0.35
    for topology in ("chain", "ring", "star", "full"):
        assert entry(summary, dataset="detector solo", split="topology", level=topology,
                     metric="accuracy: detector")["n"] == 20
    assert detector["claim_rules"] == {"without_slot_share_agrees": False, "text_helps": False}
    assert detector["zero_shot"]["status"] == "done" and detector["zero_shot"]["calls"] == 120
    assert detector["test_runs"] == {"solo": 80, "false": 40} and detector["training"]["examples_mean"] == 144
