"""The whole fake pipeline with stand-in defence arms: blocks, fake judge, analyse, pilot report, speed test."""

import json
import re
import shutil
import threading
import time

import pytest

from outbreak import analyse, bench, blocks, pilot_report
from outbreak.backends import CallCache, FakeBackend, Reply
from outbreak.score import FakeJudge
from outbreak.sim import ARMS, Hooks, read_run
from outbreak.world import TYPES, load_facts
from conftest import FIXTURE

FACTS = load_facts(FIXTURE)


class Note(Hooks):
    def after_round(self, ctx, t, records):
        if t < ctx.config.rounds:
            ctx.call("checker", "s", "Your private notes:\n\nYour last update:\n\nUpdates you just received:\n\n"
                     "This is round", t)


class BlockSeed(Hooks):
    """A monitor that always names the seed."""

    def after_round(self, ctx, t, records):
        if t == 2:
            ctx.event(t, "monitor_choice", ctx.cell.seed_node)

    def blocked(self, ctx, t):
        return {ctx.cell.seed_node} if t >= 3 else set()


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    arms = {"checker": ("false", Note), "source_rule": ("false", Hooks), "quarantine": ("false", BlockSeed),
            "placebo_checker": ("false", Note), "random_quarantine": ("false", Hooks)}
    saved = dict(ARMS)
    ARMS.update(arms)
    try:
        plan = blocks.plan_summary(FACTS, blocks.make_plan(1.8, models={"main": "fake-record", "second": "fake-copy"}))
        blocks.write_json(out / "plan.json", plan)
        backends = {"main": FakeBackend("record", FACTS), "second": FakeBackend("copy", FACTS)}
        jobs = [j for b in blocks.ORDER for j in blocks.block_jobs(b, FACTS, plan)]
        cache = CallCache(out / "cache")
        blocks.run_jobs(jobs, FACTS, plan, backends.__getitem__, cache, out / "runs", say=lambda *_: None)
        blocks.score_all(FACTS, plan, FakeJudge(FACTS), cache, out, say=lambda *_: None)
    finally:
        ARMS.clear()
        ARMS.update(saved)
    return out, plan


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


def _pilot(out):
    return pilot_report.report(FACTS, out, "c0", "fake-record")


def test_pilot_report_is_blind_to_type_and_truth(pipeline, tmp_path):
    out, _ = pipeline
    first = _pilot(out)
    text = pilot_report.as_text(first) + json.dumps(first)
    assert not re.search(r"\b(%s)\d?\b" % "|".join(TYPES), text)
    checks = {r["check"]: r for r in first["checks"]}
    assert checks["S in the false arm is at least 0.15"]["value"] is None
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


class TwoSlots:
    """A stub server that works on two requests at once."""

    def __init__(self, model, delay=0.02):
        self.model, self.digest, self.delay = model, model, delay
        self.gate, self.seeds, self.formats = threading.Semaphore(2), [], []

    def generate(self, messages, options):
        with self.gate:
            time.sleep(self.delay)
        self.seeds.append(options["seed"])
        self.formats.append("format" in options)
        return Reply("words", 200, 40, 20)


def test_speed_test():
    main, second = TwoSlots("main"), TwoSlots("second", 0.06)
    got = bench.bench(FACTS, main, second, total=2.0, say=lambda *_: None)
    a = {k: v["seconds_per_call"] for k, v in got["agent"].items()}
    assert a["2"] < 0.75 * a["1"] and a["4"] < 0.75 * a["1"]       # two slots halve the time per call
    assert got["s"] == min(a.values()) and got["parallel"] in (2, 4)
    assert got["weights"]["judge"] == pytest.approx(got["judge"]["seconds_per_call"] / got["s"])
    assert got["weights"]["ministral"] > 1.8 and set(got["weights"]) == {"judge", "oddness", "ministral"}
    assert len(set(main.seeds)) > 0.99 * len(main.seeds) and any(main.formats)
    assert blocks.make_plan(got["s"], got["weights"])["weights_measured"] == ["judge", "ministral", "oddness"]
    prompt = next(bench.agent_prompts(FACTS, bench.Config()))
    assert "Your private notes:" in prompt[1]["content"] and "Write at most 45 words" in prompt[0]["content"]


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
