"""analyse.py with a detector file and an unfinished block."""

import json
import shutil

import pytest

from outbreak import analyse, blocks
from fake_pipeline import FACTS, build


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return build(tmp_path_factory.mktemp("results"))


def test_detector_file_and_incomplete_block(pipeline, tmp_path):
    out, plan = pipeline
    copy = tmp_path / "copy"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("cache"))
    hit = {f: 0.75 for f in FACTS}
    low = {f: 0.25 for f in FACTS}
    mid = {f: (0.75 if n % 2 else 0.5) for n, f in enumerate(FACTS)}
    (copy / "detector.json").write_text(json.dumps({"per_fact": {"detector": hit,
                                                                "baselines": {"random": low, "carrier": mid}}}))
    job = blocks.block_jobs("G2", FACTS, plan)[0]
    (copy / "labels" / f"{blocks.job_run_id(job, plan)}.jsonl").unlink()
    result = analyse.analyse(FACTS, plan, copy)
    tests = {t["test"]: t for t in result["tests"]}
    # the weaker baseline comparison decides: only 10 of 20 facts differ, all in favour, p = 2^-10
    assert tests["Q3"]["p_raw"] == 2 ** -10 and tests["Q3"]["detail"]["weakest"] == "carrier"
    assert result["blocks"]["G2"] == {"planned": 80, "ready": 79, "complete": False, "used": False}
    assert tests["Q2"]["status"] == "pending" and tests["Q4 checker"]["status"] == "pending"
    assert not any(e["dataset"].startswith("evidence false") for e in result["entries"])
