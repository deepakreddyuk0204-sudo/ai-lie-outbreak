"""analyse.py on the full fake pipeline: its numbers, its units and the defence section."""

import json

import pytest

from outbreak import analyse, blocks
from outbreak.metrics import load_run
from outbreak.oddness import facts_hash
from outbreak.sim import read_run
from fake_pipeline import FACTS, build


def write_oddness(out, model, flagged, facts=FACTS):
    (out / "oddness").mkdir(exist_ok=True)
    slots = [{"fact_id": f, "slot": s, "flagged": f in flagged or (s == "companion" and f == "date0")}
             for f in facts for s in ("target", "companion")]
    (out / "oddness" / f"{model}.json").write_text(json.dumps(
        {"model": model, "facts_hash": facts_hash(facts), "slots": slots}))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return build(tmp_path_factory.mktemp("results"))


@pytest.fixture(scope="module")
def summary(pipeline):
    out, plan = pipeline
    write_oddness(out, plan["models"]["main"], ["number0", "number1"])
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


def test_question_1_without_the_flagged_facts(summary, tmp_path):
    again = summary["q1_without_flagged_facts"]
    assert again["flagged"] == ["number0", "number1"]           # a flagged companion does not count
    assert again["spread"]["n"] == 18
    want = {"all": 18, "number": 2, "date": 4}
    for level, n in want.items():
        assert entry(summary, dataset="solo", split="without flagged facts", level=level, metric="S")["n"] == n
    same = [entry(summary, dataset="solo", split=split, level="date", metric="S", slot="target")["value"]
            for split in ("type", "without flagged facts")]
    assert same[0] == same[1]
    # another model's check, or one of other facts, says nothing about this run
    write_oddness(tmp_path, "other-model", ["number0"])
    assert analyse.flagged_targets(FACTS, "fake-record", tmp_path) is None
    write_oddness(tmp_path, "fake-record", ["number0"], dict(list(FACTS.items())[:3]))
    assert analyse.flagged_targets(FACTS, "fake-record", tmp_path) is None


def test_tests_again_without_one_type(pipeline, summary):
    out, plan = pipeline
    assert set(summary["tests_without_type"]) == {x["type"] for x in FACTS.values()}
    main, again = ({t["test"]: t for t in rows} for rows in (summary["tests"], summary["tests_without_type"]["negation"]))
    assert list(main) == list(again) and not any("p_holm" in t for t in again.values())
    assert {t["n"] for k, t in again.items() if k != "Q3"} == {16}
    assert again["Q1 spread"]["detail"]["n_types"] == 4
    values = {}
    for job in blocks.block_jobs("G2", FACTS, plan):
        if FACTS[job.fact_id]["type"] != "negation":
            path = out / "runs" / f"{blocks.job_run_id(job, plan)}.jsonl"
            values.setdefault((job.fact_id, job.arm), []).append(slow_spread(out, path))
    left = {f for f, _ in values}
    want = sum(sum(values[(f, "false")]) / 2 - sum(values[(f, "true")]) / 2 for f in left) / 16
    assert again["Q2"]["statistic"] == pytest.approx(want) != main["Q2"]["statistic"]
    detector = {"per_fact": {"detector": {f: 1.0 for f in FACTS},
                             "baselines": {"random": {f: 0.5 + 0.02 * i for i, f in enumerate(FACTS)}}}}
    q3 = analyse.tests_without_type("negation", {}, {}, FACTS, plan, detector)[3]
    assert (q3["test"], q3["n"]) == ("Q3", 16)


def test_another_event_can_be_counted_as_repeats(pipeline, summary):
    out, plan = pipeline
    job = next(j for j in blocks.block_jobs("G1", FACTS, plan))
    name = f"{blocks.job_run_id(job, plan)}.jsonl"
    run = load_run(out / "runs" / name, out / "labels" / name)
    keys = [k for k, r in run.labels.items() if r["label"] == "repeats"][:3]
    for k, kind in zip(keys, ("other event", "different", "vague")):
        run.labels[k] = {**run.labels[k], "label": "mutates", "answers": {**run.labels[k]["answers"], "kind": kind}}
    again = analyse.same_answer_counts_as_repeat(run)
    assert [again.labels[k]["label"] for k in keys] == ["repeats", "mutates", "mutates"]
    assert run.labels[keys[0]]["label"] == "mutates"                   # the main analysis is left as it is
    assert sum(again.labels[k] != run.labels[k] for k in run.labels) == 1
    plain = entry(summary, dataset="solo", split="all", level="all", metric="M", slot="target")["value"]
    assert entry(summary, dataset="solo", split="another event counted as repeats", level="all", metric="M")["value"] == plain
    assert summary["q1_other_event_as_repeats"]["mutation"]["n_types"] == 5
