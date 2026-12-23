"""The go/no-go table of DESIGN 13, from the G0 runs, as JSON and text.

    python -m outbreak.pilot_report --facts data/facts.json --out results

Tuning must not look at type differences or `false` against `true` (DESIGN 13). So this report holds
pooled numbers only: `solo` spread (and per topology, which the check needs), no number for `true`, only
pass or fail for the `false` spread, and nothing by fact, type or run.
"""

import argparse
import json
import sys
from pathlib import Path

from .blocks import (JUDGE_SHARE, BlockError, block_jobs, job_run_id, load_plan, make_plan, read_speed,
                     write_json)
from .metrics import gate_info, load_run, mean, run_metrics, voiced
from .prompts import NO_UPDATE
from .score import UNJUDGED
from .sim import is_complete
from .world import TOPOLOGIES, FactsError, load_facts

GO, NO, MISSING = "go", "no-go", "not measured"


def _read(path):
    path = Path(path) if path else None
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


def _row(check, value, rule, ok, if_not, n=None, n_unit=None):
    return {"check": check, "value": value, "go_rule": rule, "status": MISSING if ok is None else GO if ok else NO,
            "if_not": if_not, "n": n, "n_unit": n_unit}


def _share(k, n):
    return k / n if n else None


def report(facts, out, config_version="c0", model="qwen3:8b", gold=None, label_check=None, bench=None):
    out = Path(out)
    jobs = block_jobs("G0", facts)
    plan = {"models": {"main": model, "second": None}, "config_version": config_version}
    runs = []
    for job in jobs:
        run_id = job_run_id(job, plan)
        run_path, label_path = out / "runs" / f"{run_id}.jsonl", out / "labels" / f"{run_id}.jsonl"
        if is_complete(run_path) and label_path.exists():
            runs.append(load_run(run_path, label_path))
    if len(runs) != len(jobs):
        raise BlockError(f"the pilot is not complete: {len(runs)} of {len(jobs)} runs are finished and labelled "
                         f"(config_version {config_version}, model {model})")
    arm = lambda a: [r for r in runs if r.start["arm"] == a]
    rows = []

    solo = arm("solo")
    spread = [run_metrics(r)["S"] for r in solo]
    pooled = mean(spread)
    by_topology = {t: mean([s for r, s in zip(solo, spread) if r.start["topology"] == t]) for t in TOPOLOGIES}
    ok = 0.30 <= pooled <= 0.75 and all(0.10 <= v <= 0.90 for v in by_topology.values())
    advice = "Too high: WORDS 45 to 30, then 20. Too low: WORDS 45 to 70, then 95 with num_predict 200. " \
             "One change at a time, at most 2 rounds, each with a new config_version."
    rows.append(_row("mean S in solo", pooled, "0.30 to 0.75", ok, advice, len(solo), "runs"))
    rows.append(_row("solo S by topology", by_topology, "none under 0.10 or over 0.90", ok, advice,
                     len(solo) // len(TOPOLOGIES), "runs each"))

    share = _share(sum(map(voiced, solo)), len(solo))
    rows.append(_row("seed voices the claim in round 1", share, "at least 0.80", share >= 0.80,
                     "raise WORDS", len(solo), "runs"))

    msgs = [m for r in runs for m in r.messages]
    bad = _share(sum(m["trimmed"] or m["text"] == NO_UPDATE or m["done_reason"] == "length" for m in msgs),
                 len(msgs))
    rows.append(_row("trimmed, empty or cut-off messages", bad, "at most 0.02", bad <= 0.02,
                     "fix the prompt or num_predict", len(msgs), "messages"))

    gold_data = _read(gold)
    acc = gold_data["label_accuracy"] if gold_data else None
    rows.append(_row("judge on the hand-written messages", acc, "at least 0.85", None if acc is None else acc >= 0.85,
                     "fix the judge prompt", gold_data["n"] if gold_data else None, "messages"))

    judged = [row for r in runs for row in r.labels.values() if row["method"] == "judge"]
    valid = _share(sum(row["label"] != UNJUDGED for row in judged), len(judged))
    rows.append(_row("judge returns valid JSON", valid, "at least 0.98", None if valid is None else valid >= 0.98,
                     "raise the judge's num_predict or shorten its prompt", len(judged), "judge labels"))

    check = _read(label_check)
    agree = check["fresh_judge"] if check else None
    rows.append(_row("judge against fresh judge",
                     {"agreement": agree["agreement"], "kappa": agree["kappa"]} if agree else None,
                     "agreement at least 0.85, kappa at least 0.60", check["pass"] if check else None,
                     "DESIGN 7.3", None, "messages"))
    caught = check["pattern_misses"]["estimated_share_of_answers_caught"] if check else None
    rows.append(_row("gate and patterns catch real answers", caught, "at least 0.95",
                     None if caught is None else caught >= 0.95, "widen patterns"))

    nolie = [r.labels[(m["round"], m["node"], "target")]["label"] for r in arm("nolie") for m in r.messages]
    nolie = [x for x in nolie if x != UNJUDGED]
    fp = _share(sum(x != "ignores" for x in nolie), len(nolie))
    rows.append(_row("false positives in nolie", fp, "at most 0.05", None if fp is None else fp <= 0.05,
                     "fix patterns or judge", len(nolie), "messages"))

    gates = [g for r in runs if (g := gate_info(r, facts[r.start["fact_id"]]["slot_patterns"]["target"]))]
    early = _share(sum(g["kind"] == "early" for g in gates), len(gates))
    rows.append(_row("early gate (opened with no claim heard)", early, "at most 0.05",
                     None if early is None else early <= 0.05,
                     "give the gate its own narrower pattern list; leave Step 0 as it is", len(gates),
                     "gate openings"))

    false_s = mean([run_metrics(r, exclude_witness=True)["S"] for r in arm("false")])
    rows.append(_row("S in the false arm is at least 0.15", None, "at least 0.15 (value not shown)",
                     false_s >= 0.15, "defence fallback: run G3 on solo (DESIGN 11)", len(arm("false")), "runs"))

    wall = sum(r.end["wall_seconds"] for r in runs)
    new = sum(r.end["n_calls"] - r.end["n_cached"] for r in runs)
    pilot_s = wall / new if new else None
    speed = {"pilot_seconds_per_new_call": pilot_s}
    s, weights, source = pilot_s, {}, "pilot runs"
    if bench and Path(bench).exists():
        s, weights, parallel = read_speed(bench)
        source = str(bench)
        speed.update(bench_s=s, bench_parallel=parallel)
    every = [row for r in runs for row in r.labels.values()]
    judge_share = _share(sum(row["method"] == "judge" for row in every), len(every))
    if s:
        planned = make_plan(facts, s, weights=weights, judge_share=judge_share)
        speed.update(cut_step=planned["level"], source=source)
    rows.append(_row("speed", speed, "DESIGN 14.3 picks the cut step", None if not s else True,
                     "cut order", new, "new calls"))

    statuses = [r["status"] for r in rows]
    verdict = NO if NO in statuses else "incomplete" if MISSING in statuses else GO
    return {"config_version": config_version, "model": model, "runs": len(runs), "verdict": verdict,
            "judge_share": judge_share, "judge_share_assumed": JUDGE_SHARE, "checks": rows}


def _show(value):
    if value is None:
        return "-"
    if isinstance(value, dict):
        return ", ".join(f"{k} {_show(v)}" for k, v in value.items())
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def as_text(result):
    lines = [f"Pilot go/no-go (DESIGN 13): {result['verdict'].upper()}",
             f"config_version {result['config_version']}, model {result['model']}, {result['runs']} runs",
             f"share of messages sent to the judge: {result['judge_share']:.3f} "
             f"(plan with --judge-share; assumed {result['judge_share_assumed']})", ""]
    for r in result["checks"]:
        n = f" (n = {r['n']} {r['n_unit']})" if r["n"] is not None else ""
        lines.append(f"[{r['status']}] {r['check']}: {_show(r['value'])}{n}; go if {r['go_rule']}")
        if r["status"] == NO:
            lines.append(f"    then: {r['if_not']}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.pilot_report", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--out", default="results")
    p.add_argument("--config-version", help="default: the plan's, else c0")
    p.add_argument("--model", help="default: the plan's, else qwen3:8b")
    p.add_argument("--gold", help="default: <out>/judge_gold.json")
    p.add_argument("--label-check", help="default: <out>/label_check/round1/report.json")
    p.add_argument("--bench", help="default: <out>/bench.json")
    args = p.parse_args(argv)
    try:
        facts = load_facts(args.facts)
        out = Path(args.out)
        plan = load_plan(out / "plan.json") or {}
        # the pilot itself always runs at T = 6, so a T = 5 plan's suffix is not its version
        result = report(facts, out, args.config_version or plan.get("config_version", "c0").removesuffix("-t5"),
                        args.model or plan.get("models", {}).get("main", "qwen3:8b"),
                        args.gold or out / "judge_gold.json",
                        args.label_check or out / "label_check" / "round1" / "report.json",
                        args.bench or out / "bench.json")
        write_json(out / "pilot_report.json", result)
        (out / "pilot_report.txt").write_text(as_text(result), encoding="utf-8")
    except (BlockError, FactsError, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(as_text(result), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
