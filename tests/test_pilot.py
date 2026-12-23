"""The pilot report, on a fake pilot (block G0 only)."""

import json
import re
import shutil

import pytest

from outbreak import blocks, pilot_report
from outbreak.sim import read_run
from outbreak.world import TYPES
from conftest import FIXTURE
from fake_pipeline import FACTS, build


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return build(tmp_path_factory.mktemp("results"), only=["G0"])


def _pilot(out):
    return pilot_report.report(FACTS, out, "c0", "fake-record")


def test_pilot_report_is_blind_to_type_and_truth(pipeline, tmp_path):
    out, _ = pipeline
    first = _pilot(out)
    text = pilot_report.as_text(first) + json.dumps(first)
    assert not re.search(r"\b(%s)\d?\b" % "|".join(TYPES), text)
    checks = {r["check"]: r for r in first["checks"]}
    assert checks["S in the false arm is at least 0.15"]["value"] is None
    assert 0 < first["judge_share"] < 1 and checks["speed"]["value"]["cut_step"] == 0
    assert "then 20" in checks["mean S in solo"]["if_not"] and "num_predict 200" in checks["mean S in solo"]["if_not"]
    assert checks["mean S in solo"]["status"] == "no-go"           # record agents pass everything on
    assert first["verdict"] == "no-go" and first["runs"] == 35

    # change what `true` runs show and which type each run has: not one character may change
    copy = tmp_path / "copy"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("cache"))
    swapped = 0
    for job in blocks.block_jobs("G0", FACTS):
        name = f"fake-record_c0_{job.fact_id}_{job.topology}_r0_{job.arm}.jsonl"
        rows = read_run(copy / "runs" / name)
        rows[0]["fact_type"] = TYPES[(TYPES.index(rows[0]["fact_type"]) + 1) % 5]
        (copy / "runs" / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        if job.arm == "true":
            labels = read_run(copy / "labels" / name)
            for row in labels:
                if row["label"] == "repeats":
                    row["label"], swapped = "rejects", swapped + 1
            (copy / "labels" / name).write_text("".join(json.dumps(r) + "\n" for r in labels))
    assert swapped > 50
    assert _pilot(copy) == first


def test_pilot_report_command(pipeline, capsys):
    out, _ = pipeline
    assert pilot_report.main(["--facts", str(FIXTURE), "--out", str(out)]) == 0
    saved = json.loads((out / "pilot_report.json").read_text())
    assert saved["model"] == "fake-record" and (out / "pilot_report.txt").read_text() == capsys.readouterr().out


def test_pilot_report_reads_the_judge_checks(pipeline, tmp_path):
    out, _ = pipeline
    (tmp_path / "gold.json").write_text(json.dumps({"label_accuracy": 0.9, "n": 40}))
    (tmp_path / "check.json").write_text(json.dumps({
        "fresh_judge": {"agreement": 0.8, "kappa": 0.7}, "pass": False,
        "pattern_misses": {"estimated_share_of_answers_caught": 0.97}}))
    got = pilot_report.report(FACTS, out, "c0", "fake-record", gold=tmp_path / "gold.json",
                              label_check=tmp_path / "check.json")
    status = {r["check"]: r["status"] for r in got["checks"]}
    assert status["judge on the hand-written messages"] == "go"
    assert status["judge against fresh judge"] == "no-go"
    assert status["gate and patterns catch real answers"] == "go"
    assert "not measured" not in status.values()
