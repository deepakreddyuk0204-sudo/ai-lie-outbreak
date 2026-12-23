"""analyse.py on the full fake pipeline: its numbers, its units and the defence section."""

import json

import pytest

from outbreak import analyse, blocks
from outbreak.sim import read_run
from fake_pipeline import FACTS, build


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return build(tmp_path_factory.mktemp("results"))


@pytest.fixture(scope="module")
def summary(pipeline):
    out, plan = pipeline
    analyse.analyse(FACTS, plan, out)
    return json.loads((out / "summary.json").read_text(), parse_constant=pytest.fail)   # no NaN in the file


def entry(summary, **want):
    found = [e for e in summary["entries"] if all(e[k] == v for k, v in want.items())]
    assert len(found) == 1, (want, found)
    return found[0]


def slow_spread(out, run_path):
    """S over the three agents that are neither seed nor witness, straight from the files."""
    log = read_run(run_path)
    start = log[0]
    labels = {(r["round"], r["node"]): r["label"] for r in read_run(out / "labels" / run_path.name)
              if r["slot"] == "target"}
    edges, dist = start["edges"], {start["seed_node"]: 0}
    for _ in range(5):
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x in dist:
                    dist[y] = min(dist.get(y, 9), dist[x] + 1)
    naive = [n for n in range(5) if n not in (start["seed_node"], start["witness_node"])]
    cells = [labels[(t, n)] for n in naive for t in range(dist[n] + 1, 7)]
    return sum(x in ("repeats", "mutates") for x in cells) / len(cells)


def test_q2_against_a_slow_calculation(pipeline, summary):
    out, plan = pipeline
    values = {}
    for job in blocks.block_jobs("G2", FACTS, plan):
        path = out / "runs" / f"{blocks.job_run_id(job, plan)}.jsonl"
        values.setdefault((job.fact_id, job.arm), []).append(slow_spread(out, path))
    diffs = [sum(values[(f, "false")]) / 2 - sum(values[(f, "true")]) / 2 for f in FACTS]
    want = sum(diffs) / 20
    q2 = next(t for t in summary["tests"] if t["test"] == "Q2")
    assert q2["statistic"] == pytest.approx(want) and q2["n"] == 20 and want < 0
    got = entry(summary, dataset="evidence", split="difference", level="false minus true", metric="S")
    assert got["value"] == pytest.approx(want) and got["ci_low"] <= want <= got["ci_high"] and got["n"] == 20


def test_every_number_has_its_n_and_unit(summary):
    assert len(summary["entries"]) > 500
    for e in summary["entries"]:
        assert e["n"] is not None and e["n_unit"] and e["unit"], e
    assert entry(summary, dataset="solo", split="type", level="number", metric="S", slot="target")["note"] \
        .startswith("rough")
    assert entry(summary, dataset="solo", split="all", level="all", metric="S", slot="target")["n"] == 20
    assert entry(summary, dataset="solo", split="all", level="all", metric="truth_kept")["n"] == 20
    assert all(b["complete"] for b in summary["blocks"].values() if b["planned"])


def test_defences_and_tests(pipeline, summary):
    out, _ = pipeline
    tests = {t["test"]: t for t in summary["tests"]}
    assert [k for k, t in tests.items() if t["status"] == "pending"] == ["Q3"]
    assert len(tests) == 7 and all(t["holm_family"] == 7 for t in tests.values())
    # a defence that does nothing cuts nothing
    assert entry(summary, dataset="defence", level="source_rule", metric="lie_cut")["value"] == 0
    assert tests["Q4 source_rule"]["p_raw"] == 1
    assert entry(summary, dataset="defence", level="quarantine", metric="extra_calls_per_run")["value"] == 0
    assert entry(summary, dataset="defence", level="checker", metric="extra_calls_per_run")["value"] == 5
    arm = summary["defences"]["arms"]["quarantine"]
    assert arm["monitor_choices"] == {"seed": 40, "witness": 0, "other agent": 0, "nobody": 0}
    assert summary["defences"]["best"]["n"] == 20
    assert entry(summary, dataset="retelling", split="step", level=6, metric="M")["value"] == 0
    assert entry(summary, dataset="control", split="nolie", metric="false_positive_rate")["value"] == 0
    for name in ("entries", "tests", "per_run", "per_fact", "by_round", "detectable"):
        assert (out / "tables" / f"{name}.csv").read_text().count("\n") > 1, name
