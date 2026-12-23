"""The fallback of DESIGN 11: G3 on `solo` with G1 as the baseline, through detector and analysis."""

import pytest

import full_run


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    return full_run.go(tmp_path_factory.mktemp("results"), "solo", only=["G1", "G2", "G3", "G3C"])


def test_q3_and_q4_are_filled_on_the_fallback(done):
    out, plan, summary, detector = done
    arms = full_run.check_defences(out, plan, summary, full_run.runs(out, plan, "G1", "solo"))
    full_run.check_detector(summary, detector)
    assert summary["defences"]["baseline_arm"] == "solo"
    for arm, found in arms.items():
        for run in found.values():
            assert not run.start["rival_in_world"] and not any(e["kind"] == "gate_opened" for e in run.events)
            labels = {row["label"] for row in run.labels.values()}
            # passing on what the checker's file says is a rejection of the lie; without a checker nobody says it
            assert ("rejects" in labels) == (arm == "checker")
    # no record in this world, so these runs say nothing about the witness or the gate
    levels = {e["level"].split(":")[0] for e in summary["entries"] if e["split"] in ("witness leak", "gate opening")}
    assert levels == {"false", "true"}
