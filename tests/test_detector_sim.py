"""The whole evaluation on synthetic runs: a planted signal in the text is found."""

import numpy as np
import pytest

from outbreak import analyse
from outbreak import detector as d
from outbreak import detector_eval as e
from synthetic import FACTS, fixed_salt, make_runs


def run(tmp_path, seed, shuffles=1, **kw):
    return e.evaluate(FACTS, make_runs(seed, **kw), fixed_salt(tmp_path / str(seed)), n_shuffles=shuffles)


def value(result, name, dataset="detector solo", split="all", level="all"):
    found = [x for x in result["entries"] if (x["dataset"], x["split"], x["level"], x["metric"]) ==
             (dataset, split, level, f"accuracy: {name}")]
    assert len(found) == 1
    return found[0]["value"]


def test_a_planted_text_signal_is_found(tmp_path):
    result = run(tmp_path, 21, signal=True)
    assert value(result, "detector") > 0.65
    assert all(value(result, "detector") > value(result, b) + 0.15 for b in d.BASELINES)
    assert value(result, "detector", "detector false") > 0.6
    test = analyse.q3_test(result)
    assert test["p"] < 0.001 and set(test["against"]) == set(d.BASELINES) and test["n"] == 20
    # it is the text: without it the detector is no better than a random carrier
    assert value(result, "detector_graph_only") < value(result, "random_carrier") + 0.1
    assert result["claim_rules"] == {"without_slot_share_agrees": True, "text_helps": True}
    for name in ("detector_without_slot_share minus random_carrier", "detector minus detector_graph_only"):
        assert [x["ci_low"] > 0 for x in result["entries"] if (x["dataset"], x["split"], x["metric"]) ==
                ("detector solo", "all", name)] == [True]
    assert result["weights"]["attributes"]["max"] < 0 and result["weights"]["carries"]["min"] > 0
    assert set(result["per_fact"]["baselines"]) == set(d.BASELINES)      # no descriptive rule enters the test
    cells = {(x["split"], x["level"]) for x in result["entries"] if x["dataset"] == "detector solo"}
    assert {("topology", t) for t in ("chain", "ring", "star", "full")} | {("final carriers", "2 or more")} <= cells
    assert all(x["ci_low"] is not None and x["ci_low"] <= x["value"] <= x["ci_high"] and x["n_unit"] == "facts"
               for x in result["entries"] if x["n"] > 1)


def test_if_the_seed_does_not_stand_out_at_all_everything_scores_a_fifth(tmp_path):
    results = [run(tmp_path, 70 + k, source_carries=False) for k in range(6)]
    for name in ("detector", *d.BASELINES):
        assert np.mean([value(r, name) for r in results]) == pytest.approx(0.2, abs=0.05), name
