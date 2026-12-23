"""Every block, G3 and G3C with the real arms included, then detector and analysis: Q3 and Q4 are filled in."""

import json

import pytest

from outbreak import analyse, detector_eval
from outbreak.sim import read_run
from conftest import FIXTURE
from fake_pipeline import FACTS
import full_run


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    return full_run.go(tmp_path_factory.mktemp("results"), "false")


def test_q3_and_q4_are_filled(done):
    out, plan, summary, detector = done
    assert all(t["status"] == "done" for t in summary["tests"]) and not summary["partial"]
    full_run.check_defences(out, plan, summary, full_run.runs(out, plan, "G2", "false"))
    full_run.check_detector(summary, detector)


def test_old_detector_results_are_refused(done, capsys):
    out, plan, _, _ = done
    args = ["--facts", str(FIXTURE), "--out", str(out)]
    path = sorted((out / "labels").glob("fake-record_*_r0_solo.jsonl"))[0]
    old, rows = path.read_text(), read_run(path)
    for row in rows:
        row["label"] = "ignores" if row["label"] == "repeats" else "repeats"
    try:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        assert analyse.main(args) == 1 and "detector_eval" in capsys.readouterr().err
        path.unlink()
        assert detector_eval.main(args) == 1 and "G1 is not" in capsys.readouterr().err
    finally:
        path.write_text(old)
    assert analyse.read_detector(analyse.load_blocks(FACTS, plan, out)[0], out)["made_from"]
