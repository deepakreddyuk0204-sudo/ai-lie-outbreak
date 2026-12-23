"""Run lists, counts against DESIGN 14.1, the cut order of 14.3, resume and the time limit."""

import json
from collections import Counter

import pytest

from outbreak import blocks
from outbreak.backends import CallCache, FakeBackend
from outbreak.sim import ARMS, is_complete, read_run
from outbreak.world import distances, make_cell
from conftest import FIXTURE


def test_pilot_runs(facts):
    jobs = blocks.block_jobs("G0", facts)
    assert {j.fact_id for j in jobs} == {"number0", "date0", "cause1", "authority1", "negation2"}
    assert Counter(j.arm for j in jobs) == {"solo": 20, "false": 5, "true": 5, "nolie": 5}
    # "on one topology": i = 0 chain, 1 star, 2 ring
    assert {(j.fact_id, j.topology) for j in jobs if j.arm == "false"} == {
        ("number0", "chain"), ("date0", "chain"), ("cause1", "star"), ("authority1", "star"), ("negation2", "ring")}


def test_counts_match_design_14_1(facts):
    plan = blocks.plan_summary(facts, blocks.base_plan(s=1.0))
    calls = {k: v["agent_calls"] for k, v in plan["blocks"].items()}
    # 14.1, typed out: G3 is 40 x 81, its controls 20 x 50
    assert calls == {"G0": 940, "G1": 2400, "G2": 1680, "G3": 3240, "G4": 520, "G5": 240, "G3C": 1000,
                     "G2X": 0, "G1R": 0, "G6": 1440}
    assert sum(v for k, v in calls.items() if k != "G6") == 10020
    # judge calls: messages x slots x 0.4, block by block (two slots in solo, false and the defence arms)
    assert {k: v["judge_calls_expected"] for k, v in plan["blocks"].items() if v["runs"]} == {
        "G0": 720, "G1": 1920, "G2": 1440, "G3": 2880, "G4": 240, "G5": 96, "G3C": 960, "G6": 720}
    runs = {k: v["runs"] for k, v in plan["blocks"].items()}
    assert runs == {"G0": 35, "G1": 80, "G2": 80, "G3": 120, "G4": 20, "G5": 40, "G3C": 40, "G2X": 0, "G1R": 0,
                    "G6": 60}


def test_ten_facts(facts):
    ten = blocks.ten_facts(facts)
    assert sorted((f["j"], f["i"]) for f in ten.values()) == [
        (0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 0), (3, 3), (4, 0), (4, 1)]
    assert set(Counter(f["i"] for f in ten.values()).values()) <= {2, 3}


# the whole plan in main-model calls, worked out by hand from 14.1 and the judge counts, per cut step:
# agent + 0.5 x ministral + 0.35 x judge + 120 + 0.2 x 320
WEIGHED = {0: 10020 + 0.5 * 1440 + 0.35 * 8976 + 184,
           1: 10020 + 0.5 * 720 + 0.35 * 8616 + 184,
           2: 9520 + 0.5 * 720 + 0.35 * 8136 + 184,
           3: 7900 + 0.5 * 720 + 0.35 * 6696 + 184,
           4: 7640 + 0.5 * 720 + 0.35 * 6576 + 184}


def test_weighed_calls_per_step(facts):
    for level, want in WEIGHED.items():
        assert blocks.weighted_calls(facts, blocks.base_plan(level)) == pytest.approx(want), level


@pytest.mark.parametrize("step", range(5))
def test_cut_level_boundaries(facts, step):
    limit = 27000 / WEIGHED[step]
    assert blocks.make_plan(facts, limit - 1e-4)["level"] == step
    assert blocks.make_plan(facts, limit + 1e-4)["level"] == step + 1


def test_last_steps_and_nothing_fits(facts):
    for level in (5, 6):
        limit = 27000 / blocks.weighted_calls(facts, blocks.base_plan(level))
        at = blocks.plan_summary(facts, blocks.make_plan(facts, limit - 1e-4))
        assert at["level"] == level and at["fits"] and "warning" not in at
        assert at["rounds"] == 5 and at["config_version"] == "c0-t5" and len(at["cuts"]) == level
    none = blocks.plan_summary(facts, blocks.make_plan(facts, limit + 1e-4))
    assert none["level"] == 6 and not none["fits"] and none["warning"].startswith("DOES NOT FIT")
    assert none["estimated_seconds"] >= 27000


def test_additions_for_a_faster_machine(facts):
    both = ["G2 on all four topologies", "repetition 1 of G1"]
    # (a) adds 1680 agent and 1440 judge calls, (b) 2400 and 1920
    with_a = WEIGHED[0] + 1680 + 0.35 * 1440
    with_b = with_a + 2400 + 0.35 * 1920
    for limit, below, above in ((27000 / with_b, both, both[:1]), (27000 / with_a, both[:1], [])):
        assert blocks.make_plan(facts, limit - 1e-4)["additions"] == below
        assert blocks.make_plan(facts, limit + 1e-4)["additions"] == above


def test_measured_weights_and_judge_share_move_the_cut(facts):
    assert blocks.make_plan(facts, 1.9)["level"] == 0
    assert blocks.make_plan(facts, 1.9, weights={"judge": 0.7})["level"] > 0
    assert blocks.make_plan(facts, 1.9, judge_share=0.8)["level"] > 0
    low = blocks.make_plan(facts, 2.0, judge_share=0.2)
    assert low["level"] == 0 and low["judge_share_measured"]            # 2.0 x 12494.8 fits
    assert blocks.make_plan(facts, 2.0)["level"] > 0


def test_runs_at_each_level(facts):
    def count(level, block, additions=()):
        return len(blocks.block_jobs(block, facts, blocks.base_plan(level, additions)))
    # G6, G3C, G3, G4 by cut step
    assert [count(k, "G6") for k in (0, 1, 5, 6)] == [60, 30, 30, 0]
    assert [count(k, "G3C") for k in (1, 2, 5, 6)] == [40, 20, 20, 0]
    assert [count(k, "G3") for k in (2, 3)] == [120, 60]
    assert [count(k, "G4") for k in (3, 4)] == [20, 10]
    assert [count(k, b) for k in (0, 6) for b in ("G1", "G2")] == [80, 80, 80, 80]
    a, b = blocks.ADDITIONS
    assert count(0, "G2X", [a]) == 80 and count(0, "G1R", [a]) == 0 and count(0, "G1R", [a, b]) == 80
    fast = blocks.base_plan(0, blocks.ADDITIONS)
    g2, extra = blocks.block_jobs("G2", facts, fast), blocks.block_jobs("G2X", facts, fast)
    assert len({(j.fact_id, j.topology) for j in g2 + extra}) == 80


def test_order_is_shuffled_and_fixed(facts):
    plan = blocks.base_plan()
    a, b = blocks.block_jobs("G1", facts, plan), blocks.block_jobs("G1", facts, plan)
    assert a == b
    listed = [(f, t) for f in facts for t in ("chain", "ring", "star", "full")]
    got = [(j.fact_id, j.topology) for j in a]
    assert got != listed and sorted(got) == sorted(listed)
    with pytest.raises(blocks.BlockError, match="plan"):
        blocks.block_jobs("G1", facts)


def test_expected_calls_against_fake_runs(facts, tmp_path):
    """Echo agents spread every prompt change, the worst case for the cache: the formulas must still hold."""
    some = {k: facts[k] for k in ("number0", "date1", "cause2", "authority3")}
    plan = {**blocks.base_plan(), "models": {"main": "fake-echo", "second": "fake-copy"}}
    backend = FakeBackend("echo", some)
    cache = CallCache(tmp_path / "cache")
    new = {}
    for block in ("G1", "G2", "G4", "G5"):
        for job in blocks.block_jobs(block, some, plan):
            done = blocks.run_jobs([job], some, plan, lambda role: backend, cache, tmp_path / "runs", say=lambda *_: None)
            new[job] = done["new_calls"]
    for job, got in new.items():
        if job.block == "G2":
            # The record opens in round d + 1 and the change then moves one link per round, so
            # DESIGN 14.1's R - 9 is an upper bound, reached where the witness reaches everyone at once.
            cell = make_cell(some[job.fact_id], job.topology, 0)
            gate = distances(job.topology, cell.seed_node)[cell.witness_node] + 1
            from_witness = distances(job.topology, cell.witness_node)
            want = sum(from_witness[n] <= t - gate for t in range(gate, 7) for n in range(5))
            assert got == want <= blocks.agent_calls(job) == 21, job
        elif job.block == "G4":
            # likewise R - 4: the missing claim is noticed one link further each round
            from_seed = distances(job.topology, make_cell(some[job.fact_id], job.topology, 0).seed_node)
            want = sum(from_seed[n] <= t - 1 for t in range(1, 7) for n in range(5))
            assert got == want <= blocks.agent_calls(job) == 26, job
        else:
            assert got == blocks.agent_calls(job), job
    assert sum(got for job, got in new.items() if job.block == "G1") == 16 * 30


def test_resume_and_time_limit(facts, tmp_path):
    plan = {**blocks.base_plan(), "models": {"main": "fake-copy", "second": "fake-never"}}
    jobs = blocks.block_jobs("G4", facts, plan)[:6]
    backend, cache, out, said = FakeBackend("copy", facts), CallCache(tmp_path / "c"), tmp_path / "runs", []
    clock = lambda: 10.0 * len(list(out.glob("*.jsonl")))        # each finished run takes 10 s
    first = blocks.run_jobs(jobs, facts, plan, lambda r: backend, cache, out, 25, clock, said.append)
    # runs start at 0, 10 and 20 s; at 30 s no new one starts
    assert (first["done"], first["left"], first["stopped"]) == (3, 3, True)
    assert sum(is_complete(p) for p in out.glob("*.jsonl")) == 3 and not list(out.glob("*.part"))
    assert "min of agent calls left" in said[0] and "3 runs left" in said[-1]
    # a half-written run from a crash is made again
    run_id = blocks.job_run_id(jobs[3], plan)
    (out / f"{run_id}.jsonl.part").write_text("{")
    second = blocks.run_jobs(jobs, facts, plan, lambda r: backend, cache, out, say=said.append)
    assert (second["done"], second["skipped"], second["left"], second["stopped"]) == (3, 3, 0, False)
    assert read_run(out / f"{run_id}.jsonl")[-1]["type"] == "run_end"


def test_five_round_grid_runs_five_rounds(facts, tmp_path):
    plan = blocks.base_plan(5, models={"main": "fake-copy", "second": "fake-never"})
    job = blocks.block_jobs("G1", facts, plan)[0]
    backend = FakeBackend("copy", facts)
    blocks.run_jobs([job], facts, plan, lambda r: backend, CallCache(tmp_path / "c"), tmp_path / "runs", say=lambda *_: None)
    log = read_run(tmp_path / "runs" / f"{blocks.job_run_id(job, plan)}.jsonl")
    assert log[0]["rounds"] == 5 and log[0]["config_version"] == "c0-t5" and log[-1]["n_calls"] == 25


def test_cli(tmp_path, capsys, monkeypatch):
    # as if outbreak/defences.py were not there
    monkeypatch.setattr(blocks, "load_defences", lambda: None)
    for arm in blocks.DEFENCES + blocks.CONTROLS:
        monkeypatch.delitem(ARMS, arm, raising=False)
    base = ["--facts", str(FIXTURE), "--out", str(tmp_path)]
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G1"]) == 1
    assert "needs a plan" in capsys.readouterr().err
    assert blocks.main(["plan", *base, "--s", "1.8", "--model", "fake-record", "--second-model", "fake-copy"]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["level"] == 0 and plan["s"] == 1.8 and plan["blocks"]["G1"]["runs"] == 80
    assert blocks.main(["plan", *base, "--s", "3.0"]) == 1
    assert "exists" in capsys.readouterr().err
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G3"]) == 1
    error = capsys.readouterr().err
    assert "G3 needs the defence arms" in error and "checker" in error and "not registered" in error
    assert blocks.main(["run", *base, "--backend", "fake", "--upto", "G4"]) == 1       # fails before any run
    assert not (tmp_path / "runs").exists()
    capsys.readouterr()
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4", "--time-limit", "0"]) == 0
    assert "done=0 skipped=0 left=20" in capsys.readouterr().out
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4"]) == 0
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4"]) == 0
    assert "done=0 skipped=20" in capsys.readouterr().out
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4", "--words", "30"]) == 1
    assert "plan fixes words" in capsys.readouterr().err


def test_plan_from_bench_file(tmp_path):
    (tmp_path / "bench.json").write_text(json.dumps({"s": 2.15, "parallel": 4, "weights": {}}))
    assert blocks.main(["plan", "--facts", str(FIXTURE), "--out", str(tmp_path),
                        "--speed", str(tmp_path / "bench.json")]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    # 2.15 s: step 3 is the first that fits (27000 / 2.15 = 12558)
    assert (plan["level"], plan["parallel"], plan["models"]["main"]) == (3, 4, "qwen3:8b") and plan["fits"]


def test_words_and_num_predict_need_a_new_config_version(tmp_path, capsys):
    base = ["--facts", str(FIXTURE), "--out", str(tmp_path)]
    g0 = ["run", *base, "--backend", "fake", "--block", "G0"]
    assert blocks.main(g0) == 0
    for change in (["--words", "70"], ["--num-predict", "200"]):
        capsys.readouterr()
        assert blocks.main(g0 + change) == 1
        assert "new --config-version" in capsys.readouterr().err
        assert blocks.main(["plan", *base, "--s", "1.5", *change]) == 1
        assert "new --config-version" in capsys.readouterr().err
    assert blocks.main(g0 + ["--words", "95", "--num-predict", "200", "--config-version", "c1"]) == 0
    logs = [read_run(p)[0] for p in (tmp_path / "runs").glob("*_c1_*.jsonl")]
    assert len(logs) == 35 and {(r["words_limit"], r["options"]["num_predict"]) for r in logs} == {(95, 200)}
    assert blocks.main(["plan", *base, "--s", "1.5", "--words", "95", "--num-predict", "200",
                        "--config-version", "c1", "--judge-share", "0.3", "--model", "fake-record",
                        "--second-model", "fake-copy"]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert (plan["words"], plan["num_predict"], plan["judge_share"]) == (95, 200, 0.3)
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4"]) == 0
    logs = [read_run(p) for p in (tmp_path / "runs").glob("*_c1_*_nolie.jsonl")]
    assert all(r[0]["options"]["num_predict"] == 200 and r[0]["words_limit"] == 95 for r in logs)
    capsys.readouterr()
    assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4", "--num-predict", "120"]) == 1
    assert "plan fixes num_predict" in capsys.readouterr().err


def test_two_processes_split_by_fact_make_the_same_runs(facts, tmp_path, capsys):
    texts = {}
    for name, shares in (("whole", [[]]), ("split", [["--share", "2/2"], ["--share", "1/2"]])):
        base = ["--facts", str(FIXTURE), "--out", str(tmp_path / name)]
        assert blocks.main(["plan", *base, "--s", "1.8", "--model", "fake-record", "--second-model", "fake-copy"]) == 0
        for share in shares:
            assert blocks.main(["run", *base, "--backend", "fake", "--block", "G4", *share]) == 0
            assert blocks.main(["score", *base, "--backend", "fake", *share]) == 0
        texts[name] = {f.name: [r["text"] for r in map(json.loads, f.read_text().splitlines())
                                if r["type"] == "message"] for f in (tmp_path / name / "runs").glob("*.jsonl")}
        assert len(list((tmp_path / name / "labels").glob("*.jsonl"))) == len(texts[name]) == 20
    assert texts["whole"] == texts["split"]
    parts = [blocks.share_of_facts(facts, f"{k}/3") for k in (1, 2, 3)]
    assert set.union(*parts) == set(facts) and sum(map(len, parts)) == len(facts)
    for bad in ("0/2", "3/2", "2", "a/b"):
        with pytest.raises(blocks.BlockError):
            blocks.share_of_facts(facts, bad)
