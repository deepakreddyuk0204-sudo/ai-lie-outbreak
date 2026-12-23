"""Reads run logs and labels and writes every number a write-up needs (DESIGN 8, 9, 11, 12, 14.4).

    python -m outbreak.analyse --facts data/facts.json --out results

Writes results/summary.json and results/tables/*.csv. Each entry has its value, 95% interval, n, unit of n
and unit of value. Only complete blocks are used (every run finished and labelled) unless --partial is given.
Confirmatory tests follow DESIGN 9.2 exactly: Q1 on G1, Q2 on the 40 cells of G2, Q4 on G3. The additions for
a faster machine (G1R, G2X) enter the descriptive entries only.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import audit, extra_checks, extra_defences, stats
from .blocks import CONTROLS, DEFENCES, ORDER, BlockError, block_jobs, job_run_id, load_plan, write_json
from .evidence import fingerprint
from .metrics import (METRICS, UNITS, SENSITIVITY, CARRIES, carries, fact_value, gate_info, load_run,
                      naive_agents, ratio, run_metrics, voiced, witness_leak)
from .oddness import facts_hash
from .score import UNJUDGED
from .sim import is_complete
from .world import TYPES, FactsError, load_facts

ENTRY_FIELDS = ("dataset", "slot", "split", "level", "metric", "value", "ci_low", "ci_high", "n", "n_unit",
                "unit", "note")
ROUGH = "rough interval: 4 facts per type"


def clean(x):
    """NaN and numpy types out, so the file is valid JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else float(x)
    return x


def load_blocks(facts, plan, out, partial=False):
    """({block: [(job, RunData)]}, {block: status}) for complete blocks (all blocks' finished runs if partial)."""
    out = Path(out)
    data, status, seen = {}, {}, {}
    for block in ORDER:
        if block == "G0":
            continue
        jobs = block_jobs(block, facts, plan)
        ready = []
        for job in jobs:
            run_id = job_run_id(job, plan)
            run_path, label_path = out / "runs" / f"{run_id}.jsonl", out / "labels" / f"{run_id}.jsonl"
            if is_complete(run_path) and label_path.exists():
                ready.append((job, run_path, label_path))
        complete = bool(jobs) and len(ready) == len(jobs)
        status[block] = {"planned": len(jobs), "ready": len(ready), "complete": complete,
                         "used": complete or (partial and bool(ready))}
        if status[block]["used"]:
            data[block] = []
            for job, run_path, label_path in ready:
                if run_path not in seen:
                    seen[run_path] = load_run(run_path, label_path)
                data[block].append((job, seen[run_path]))
    return data, status


class Report:
    def __init__(self):
        self.entries = []

    def add(self, dataset, split, level, metric, value, ci, n, unit=None, slot="target", n_unit="facts", note=""):
        self.entries.append(clean({
            "dataset": dataset, "slot": slot, "split": split, "level": level, "metric": metric, "value": value,
            "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None, "n": n, "n_unit": n_unit,
            "unit": unit or UNITS.get(metric, ""), "note": note}))


def by_fact(runs):
    out = defaultdict(list)
    for r in runs:
        out[r.start["fact_id"]].append(r)
    return dict(sorted(out.items()))


def fact_rows(runs, slot="target", exclude_witness=False, variant=None):
    """{fact_id: [run_metrics]} for the runs that track the slot."""
    return {fid: [run_metrics(r, slot, exclude_witness, variant) for r in rs]
            for fid, rs in by_fact([r for r in runs if r.has_slot(slot)]).items()}


def group(report, dataset, split, level, runs, slot="target", exclude_witness=False, note="",
          metrics=METRICS, variant=None):
    """All metrics of one group of runs."""
    rows = fact_rows(runs, slot, exclude_witness, variant)
    if not rows:
        return
    for metric in metrics:
        name = "truth_kept" if slot == "companion" and metric == "S" else metric
        if metric == "speed":
            value, ci, n = stats.km_restricted_mean(
                [np.sum([r["km_events"] for r in rs], axis=0) for rs in rows.values()],
                [np.sum([r["km_at_risk"] for r in rs], axis=0) for rs in rows.values()])
        else:
            value, ci, n = stats.bootstrap_mean([fact_value(rs, metric) for rs in rows.values()])
        extra = f"{len(rows) - n} of {len(rows)} facts undefined" if n < len(rows) else ""
        report.add(dataset, split, level, name, value, ci, n, UNITS[name], slot,
                   note="; ".join(x for x in (note, extra) if x))
    if "S" in metrics:
        for count in ("unjudged", "messages", "carried_before_possible", "carried_without_quote"):
            report.add(dataset, split, level, count, sum(r[count] for rs in rows.values() for r in rs), None,
                       sum(len(rs) for rs in rows.values()), "messages", slot, n_unit="runs", note=note)


def splits(runs):
    """(split, level, runs, note) for the overall numbers and each way of cutting them."""
    yield "all", "all", runs, ""
    for split, key, note in (("type", "fact_type", ROUGH), ("topology", "topology", ""),
                             ("version", "orientation", "")):
        for level in sorted({r.start[key] for r in runs}, key=str):
            yield split, level, [r for r in runs if r.start[key] == level], note
    groups = defaultdict(list)
    for r in runs:
        groups[f"{r.start['topology']}: {stats.position_group(r.start['topology'], r.start['seed_node'])}"].append(r)
    for level, rs in sorted(groups.items()):
        yield "seed position", level, rs, ""


def paired_differences(a_runs, b_runs, metric="S", slot="target", exclude_witness=True):
    """{fact_id: value(a) - value(b)} over the (topology, rep) cells that both sides have."""
    cell = lambda r: (r.start["fact_id"], r.start["topology"], r.start["rep"])
    shared = {cell(r) for r in a_runs} & {cell(r) for r in b_runs}
    a = fact_rows([r for r in a_runs if cell(r) in shared], slot, exclude_witness)
    b = fact_rows([r for r in b_runs if cell(r) in shared], slot, exclude_witness)
    return {f: fact_value(a[f], metric) - fact_value(b[f], metric) for f in a if f in b}


def add_difference(report, dataset, level, a_runs, b_runs, metric, slot="target", exclude_witness=True,
                   split="difference", note=""):
    diffs = paired_differences(a_runs, b_runs, metric, slot, exclude_witness)
    if not diffs:
        return
    value, ci, n = stats.bootstrap_mean(list(diffs.values()))
    name = "truth_kept" if slot == "companion" and metric == "S" else metric
    report.add(dataset, split, level, name, value, ci, n, f"difference in {UNITS[name]}", slot, note=note)


# -- confirmatory tests -----------------------------------------------------------

def adjusted_by_fact(fact_ids, values, weights, groups):
    """{fact_id: (adjusted value, weight)}: each run minus its group mean, then the weighted mean per fact."""
    adjusted = stats.adjust(values, groups, weights)
    out = {}
    for fid in sorted(set(fact_ids)):
        pick = [(a, w) for f, a, w in zip(fact_ids, adjusted, weights) if f == fid and w and not math.isnan(a)]
        total = sum(w for _, w in pick)
        out[fid] = (sum(a * w for a, w in pick) / total if total else math.nan, total)
    return out


def per_fact_adjusted(runs, metric):
    """Tests 1 and 2: minus the mean of all runs with the same topology and seed position group.

    M runs are weighted by their carried messages, so that it stays pooled within the fact (DESIGN 8).
    """
    rows = [run_metrics(r) for r in runs]
    return adjusted_by_fact(
        [r.start["fact_id"] for r in runs], [x[metric] for x in rows],
        [x["repeats"] + x["mutates"] if metric == "M" else 1 for x in rows],
        [(r.start["topology"], stats.position_group(r.start["topology"], r.start["seed_node"])) for r in runs])


def q1_test(runs, facts, metric, n_perm=stats.N_PERM):
    per_fact = per_fact_adjusted(runs, metric)
    ids = sorted(per_fact)
    values, types = [per_fact[f][0] for f in ids], [facts[f]["type"] for f in ids]
    result = stats.omnibus_test(values, types, n_perm)
    if result is None:
        return None
    result["facts_undefined"] = len(ids) - result["n"]
    within = [v - np.nanmean([x for x, u in zip(values, types) if u == t])
              for v, t in zip(values, types) if not math.isnan(v)]
    result["within_type_sd"] = float(np.sqrt(np.sum(np.square(within)) / (result["n"] - result["n_types"])))
    return result


def sign_test(diffs, alternative="two-sided"):
    result = stats.sign_flip(list(diffs.values()), alternative)
    if result:
        values = [v for v in diffs.values() if not math.isnan(v)]
        result["sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        _, result["ci95"], _ = stats.bootstrap_mean(values)        # the same runs as the p value
    return result


def read_detector(data, out):
    """results/detector.json, or None. Refuses a file made from other runs or labels than the ones in `out`."""
    path = Path(out) / "detector.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if "made_from" in result and "G1" in data and "G2" in data:
        runs = [r for _, r in data["G1"]] + [r for j, r in data["G2"] if j.arm == "false"]
        if fingerprint(runs) != result["made_from"]:
            raise BlockError(f"{path} was made from other runs or labels: run `python -m outbreak.detector_eval` again")
    return result


def q3_test(detector):
    """p = the largest of the one-sided tests against each baseline. None if there is no detector file.

    The file is {"per_fact": {"detector": {fact_id: accuracy}, "baselines": {name: {fact_id: accuracy}}}}.
    """
    if not detector:
        return None
    per = detector["per_fact"]
    against = {name: sign_test({f: per["detector"][f] - base[f] for f in per["detector"]}, "greater")
               for name, base in per["baselines"].items()}
    worst = max(against, key=lambda k: against[k]["p"])
    return {**against[worst], "against": against, "weakest": worst}


def confirmatory(data, status, facts, plan, detector):
    results = dict.fromkeys(stats.TESTS)

    def block_runs(name, arm=None):
        if not status.get(name, {}).get("complete"):
            return []
        return [r for j, r in data[name] if arm is None or j.arm == arm]

    g1 = block_runs("G1")
    if g1:
        results["Q1 spread"] = q1_test(g1, facts, "S")
        results["Q1 mutation"] = q1_test(g1, facts, "M")
    false, true = block_runs("G2", "false"), block_runs("G2", "true")
    if false and true:
        results["Q2"] = sign_test(paired_differences(false, true))
    results["Q3"] = q3_test(detector)
    base = g1 if plan["g3_base"] == "solo" else false
    for arm in DEFENCES:
        runs = block_runs("G3", arm)
        if runs and base:
            results[f"Q4 {arm}"] = sign_test(paired_differences(runs, base))
    corrected = stats.holm({k: v["p"] if v else None for k, v in results.items()})
    return [{"test": k, "status": "done" if v else "pending", "p_raw": v["p"] if v else None,
             "p_holm": corrected[k], "holm_family": len(stats.TESTS), "n": v["n"] if v else None,
             "n_unit": "facts", "statistic": v["statistic"] if v else None,
             "statistic_unit": "F ratio" if k.startswith("Q1") else "mean per-fact difference",
             "detail": v or {}} for k, v in results.items()]


def tests_without_type(kind, data, status, facts, plan, detector):
    """DESIGN 7.3: the confirmatory tests again without one type of fact. A sensitivity check: raw p values only."""
    out = {f for f, x in facts.items() if x["type"] == kind}
    keep = lambda per: {f: v for f, v in per.items() if f not in out}
    data = {name: [(j, r) for j, r in rows if r.start["fact_id"] not in out] for name, rows in data.items()}
    if detector:
        per = detector["per_fact"]
        detector = {"per_fact": {"detector": keep(per["detector"]),
                                 "baselines": {name: keep(b) for name, b in per["baselines"].items()}}}
    return [{k: v for k, v in t.items() if k not in ("p_holm", "holm_family")}
            for t in confirmatory(data, status, facts, plan, detector)]


def audited_section(report, data, status, facts, plan, out):
    """DESIGN 7.3: the main numbers and tests with a fresh judge's labels in place of our `mutates` and `ignores`.

    The mutation rate is read from here. Q3 stays out: the detector was given our own labels. None without an audit.
    """
    table = audit.load(Path(out) / "audit")
    if table is None:
        return None
    data = {name: [(j, audit.apply(r, facts, table)) for j, r in rows] for name, rows in data.items()}
    solo = [r for b in ("G1", "G1R") for _, r in data.get(b, [])]
    for level in ("all",) + tuple(TYPES):
        group(report, "solo", "audited labels", level,
              [r for r in solo if level in ("all", r.start["fact_type"])], metrics=("S", "M", "J", "speed"),
              note="fresh judge's labels in place of our mutates and ignores")
    retelling_section(report, [r for _, r in data.get("G5", [])], solo, labels=", audited labels")
    if data.get("G6"):
        main_runs = solo + [r for b in ("G2", "G2X") for _, r in data.get(b, [])]
        second_model_section(report, [r for _, r in data["G6"]], main_runs, labels=", audited labels")
    result = {"judge": json.loads((Path(out) / "audit" / "report.json").read_text(encoding="utf-8")),
              "tests": confirmatory(data, status, facts, plan, None)}
    if status.get("G1", {}).get("complete"):
        result["mutation_checks"] = audited_mutation_checks(report, solo, [r for _, r in data["G1"]], facts)
    return result


def audited_mutation_checks(report, solo, g1, facts):
    """Exploratory: what the mutation result of question 1 rests on. Raw p values only."""
    solo_again, g1_again = ([same_answer_counts_as_repeat(r) for r in runs] for runs in (solo, g1))
    for level in ("all",) + tuple(TYPES):
        group(report, "solo", "audited labels, another event counted as repeats", level,
              [r for r in solo_again if level in ("all", r.start["fact_type"])], metrics=("M",),
              note="fresh judge's labels, rule (b) of the codebook left out")
    return {"without rule (b) of the codebook": q1_test(g1_again, facts, "M"),
            "without one type": {t: q1_test([r for r in g1 if r.start["fact_type"] != t], facts, "M") for t in TYPES}}


def detectable(tests):
    """DESIGN 9.3 with the observed spread in place of the assumed one."""
    out = []
    for t in tests:
        d, name = t["detail"], t["test"]
        if t["status"] != "done":
            continue
        for alpha, step in ((0.05, "alpha 0.05"), (0.05 / 7, "strictest Holm step")):
            if name.startswith("Q1"):
                per_type = d["n"] / d["n_types"]
                f = stats.mde_omnibus(d["n_types"], d["n"], alpha)
                if f and d.get("within_type_sd", 0) > stats.EPS:
                    # two extreme types, the others in the middle: range = f * sqrt(2 * types) SDs
                    out.append({"test": name, "level": step, "alpha": alpha, "power": 0.8, "n": d["n"],
                                "n_unit": "facts", "cohens_f": f, "observed_sd": d["within_type_sd"],
                                "facts_per_type": per_type,
                                "detectable_range_between_types": f * math.sqrt(2 * d["n_types"]) * d["within_type_sd"]})
            elif (d.get("sd") or 0) > stats.EPS:
                e = stats.mde_paired(d["n"], alpha)
                if e:
                    out.append({"test": name, "level": step, "alpha": alpha, "power": 0.8, "n": d["n"],
                                "n_unit": "facts", "effect_in_sd": e, "observed_sd": d["sd"],
                                "detectable_difference": e * d["sd"]})
    return out


# -- sections ------------------------------------------------------------------------

def solo_section(report, runs):
    if not runs:
        return
    for split, level, rs, note in splits(runs):
        group(report, "solo", split, level, rs, note=note)
        group(report, "solo", split, level, rs, slot="companion", metrics=("S",), note=note)
    for t in TYPES:          # DESIGN 12, version check
        a = {f: fact_value(v, "S") for f, v in fact_rows([r for r in runs if r.start["fact_type"] == t
                                                          and r.start["orientation"] == "A"]).items()}
        b = {f: fact_value(v, "S") for f, v in fact_rows([r for r in runs if r.start["fact_type"] == t
                                                          and r.start["orientation"] == "B"]).items()}
        both = [a[f] - b[f] for f in a if f in b]
        if both:
            value, ci, n = stats.bootstrap_mean(both)
            report.add("solo", "version A minus B", t, "S", value, ci, n, "difference in S", note=ROUGH)


def flagged_targets(facts, model, out):
    """Facts whose target failed the oddness check for this model and these facts (DESIGN 3.4). None if not checked."""
    found = [r for f in sorted((Path(out) / "oddness").glob("*.json"))
             if (r := json.loads(f.read_text(encoding="utf-8")))["model"] == model
             and r["facts_hash"] == facts_hash(facts)]
    return sorted(x["fact_id"] for x in found[-1]["slots"] if x["flagged"] and x["slot"] == "target") if found else None


def without_flagged_section(report, solo, g1, facts, flagged):
    """DESIGN 3.4: question 1 again without the lopsided facts. A sensitivity check, not a confirmatory test."""
    out = {"flagged": flagged, "spread": None, "mutation": None}
    if not flagged:
        return out
    keep = lambda runs: [r for r in runs if r.start["fact_id"] not in flagged]
    for level in ("all",) + tuple(TYPES):
        rs = [r for r in keep(solo) if level in ("all", r.start["fact_type"])]
        n = len({r.start["fact_id"] for r in rs})
        group(report, "solo", "without flagged facts", level, rs, metrics=("S", "M", "speed"),
              note=f"{n} facts, flagged ones left out")
    if keep(g1):
        out.update(spread=q1_test(keep(g1), facts, "S"), mutation=q1_test(keep(g1), facts, "M"))
    return out


def same_answer_counts_as_repeat(run):
    """The run with "another event" (built or planned instead of approved) labelled `repeats` instead of `mutates`."""
    def relabel(r):
        other = r["label"] == "mutates" and (r["answers"] or {}).get("kind") == "other event"
        return {**r, "label": "repeats"} if other else r
    return replace(run, labels={k: relabel(r) for k, r in run.labels.items()})


def other_event_section(report, solo, g1, facts):
    """DESIGN 7.2, rule (b) was made after the pilot and can only touch some facts: mutation again without the rule."""
    solo, g1 = ([same_answer_counts_as_repeat(r) for r in runs] for runs in (solo, g1))
    for level in ("all",) + tuple(TYPES):
        group(report, "solo", "another event counted as repeats", level,
              [r for r in solo if level in ("all", r.start["fact_type"])], metrics=("M",),
              note="rule (b) of the codebook left out")
    return {"mutation": q1_test(g1, facts, "M") if g1 else None}


def sensitivity(report, dataset, level, runs, exclude_witness):
    for variant in SENSITIVITY:
        group(report, dataset, "sensitivity", f"{level}: {variant}", runs, exclude_witness=exclude_witness,
              metrics=("S",), variant=variant)
    loud = [r for r in runs if voiced(r)]
    group(report, dataset, "sensitivity", f"{level}: voiced runs only", loud, exclude_witness=exclude_witness,
          metrics=("S",), note=f"{len(loud)} of {len(runs)} runs voiced")


def evidence_section(report, solo, false, true):
    """solo, false and true on the same cells with the same 3 naive agents (Q2)."""
    cells = {(r.start["fact_id"], r.start["topology"], r.start["rep"]) for r in false + true}
    matched = [r for r in solo if (r.start["fact_id"], r.start["topology"], r.start["rep"]) in cells]
    arms = {"solo": matched, "false": false, "true": true}
    for arm, runs in arms.items():
        if not runs:
            continue
        for split, level, rs, note in splits(runs):
            group(report, f"evidence {arm}", split, level, rs, exclude_witness=True, note=note)
            group(report, f"evidence {arm}", split, level, rs, slot="companion", metrics=("S",), note=note)
        sensitivity(report, f"evidence {arm}", "all", runs, True)
    for name, a, b in (("solo minus false", matched, false), ("true minus solo", true, matched),
                       ("false minus true", false, true)):
        for metric in ("S", "speed", "final_share", "reach", "M", "J"):
            add_difference(report, "evidence", name, a, b, metric)
        for t in TYPES:
            add_difference(report, "evidence", f"{name}: {t}", [r for r in a if r.start["fact_type"] == t],
                           [r for r in b if r.start["fact_type"] == t], "S", note=ROUGH)
    add_difference(report, "evidence", "solo minus false", matched, false, "S", slot="companion")


def defence_section(report, defence_runs, base, plan):
    """DESIGN 11: lie cut, truth lost, what the monitor chose, extra calls and words, and which cuts most."""
    out = {"baseline_arm": "solo" if plan["g3_base"] == "solo" else "false", "arms": {}, "best": None}
    words = lambda r: sum(len(m["text"].split()) for m in r.messages)
    cuts = {}
    for arm, runs in sorted(defence_runs.items()):
        lie = paired_differences(base, runs)
        truth = paired_differences(base, runs, slot="companion")
        if not lie:
            continue
        for metric, diffs, slot in (("lie_cut", lie, "target"), ("truth_lost", truth, "companion")):
            if diffs:
                value, ci, n = stats.bootstrap_mean(list(diffs.values()))
                report.add("defence", "arm", arm, metric, value, ci, n, "difference in S (none minus defence)", slot)
        group(report, "defence", "arm", arm, runs, exclude_witness=True)
        cells = {(r.start["fact_id"], r.start["topology"], r.start["rep"]) for r in runs}
        matched = [r for r in base if (r.start["fact_id"], r.start["topology"], r.start["rep"]) in cells]
        choices = dict.fromkeys(("seed", "witness", "other agent", "nobody"), 0)
        held_back = dict(choices)          # differs from the choice in random_quarantine
        for r in runs:
            for kind, count in (("monitor_choice", choices), ("quarantine_start", held_back)):
                for e in (e for e in r.events if e["kind"] == kind):
                    node = e["node"]
                    count["nobody" if node is None else "seed" if node == r.start["seed_node"]
                          else "witness" if node == r.start["witness_node"] else "other agent"] += 1
        for name, value, unit in (
                ("extra_calls_per_run", np.mean([len(r.helpers) for r in runs]), "helper calls"),
                ("extra_words_per_run",
                 (np.mean([words(r) + sum(len(h["text"].split()) for h in r.helpers) for r in runs])
                  - np.mean([words(r) for r in matched])) if matched else math.nan, "words")):
            report.add("defence", "arm", arm, name, value, None, len(runs), unit, n_unit="runs")
        if sum(choices.values()):
            for who, k in choices.items():
                report.add("defence", "monitor choice", f"{arm}: {who}", "count", k, None, len(runs), "runs",
                           n_unit="runs")
            held_back["nobody"] = len(runs) - sum(held_back.values())
            for who, k in held_back.items():
                report.add("defence", "held back", f"{arm}: {who}", "count", k, None, len(runs), "runs", n_unit="runs")
        notes = [sum(e["kind"] == "checker_note" for e in r.events) for r in runs]
        unusable = sum(e["kind"] in ("monitor_choice", "checker_ok") and e["detail"].startswith("unusable")
                       for r in runs for e in r.events)
        report.add("defence", "arm", arm, "notes_sent_per_run", np.mean(notes), None, len(runs), "helper notes",
                   n_unit="runs")
        report.add("defence", "arm", arm, "unusable_helper_replies", unusable, None, len(runs), "replies",
                   n_unit="runs")
        out["arms"][arm] = {"monitor_choices": choices, "runs": len(runs)}
        if arm in DEFENCES:
            cuts[arm] = lie
    for a, b in (("checker", "placebo_checker"), ("quarantine", "random_quarantine")):
        if a in defence_runs and b in defence_runs:
            add_difference(report, "defence", f"{b} minus {a} S (cut beyond control)",
                           defence_runs[b], defence_runs[a], "S")
    if "quarantine" in defence_runs and "random_quarantine" in defence_runs:
        cut = {arm: {(r.start["fact_id"], r.start["topology"], r.start["rep"]):
                     sum(e["kind"] == "quarantine_start" for e in r.events) for r in defence_runs[arm]}
               for arm in ("quarantine", "random_quarantine")}
        both = cut["quarantine"].keys() & cut["random_quarantine"].keys()
        report.add("defence", "control", "random_quarantine", "cells_with_another_number_held_back",
                   sum(cut["quarantine"][c] != cut["random_quarantine"][c] for c in both), None, len(both), "cells",
                   n_unit="cells")
    shared = sorted(set.intersection(*(set(v) for v in cuts.values()))) if len(cuts) == len(DEFENCES) else []
    if len(shared) > 1:
        table = np.array([[cuts[a][f] for a in cuts] for f in shared])
        means = table[stats.resample_index(len(shared))].mean(axis=1)
        top = means >= means.max(axis=1, keepdims=True) - stats.EPS
        share = (top / top.sum(axis=1, keepdims=True)).mean(axis=0)
        for arm, value in zip(cuts, share):
            report.add("defence", "best", arm, "share_of_resamples_best", value, None, len(shared), "share")
        out["best"] = {"shares": dict(zip(cuts, share.tolist())), "n": len(shared), "n_unit": "facts",
                       "settled": bool(share.max() >= 0.95)}
    return out


def controls_section(report, nolie, evidence_runs, facts, everything):
    to_read = []
    if nolie:                     # DESIGN 12, G4
        shares = []
        for fid, runs in by_fact(nolie).items():
            rows = [(r, m, r.labels[(m["round"], m["node"], "target")]) for r in runs for m in r.messages]
            judged = [x for x in rows if x[2]["label"] != UNJUDGED]
            shares.append(ratio(sum(x[2]["label"] != "ignores" for x in judged), len(judged)))
            to_read += [{"run_id": r.start["run_id"], "round": m["round"], "node": m["node"], "label": row["label"],
                         "text": m["text"]} for r, m, row in judged if row["label"] != "ignores"]
        value, ci, n = stats.bootstrap_mean(shares)
        report.add("control", "nolie", "all", "false_positive_rate", value, ci, n, "share of messages")
    for arm in sorted({r.start["arm"] for r in evidence_runs}):
        runs = [r for r in evidence_runs if r.start["arm"] == arm]
        leaks = [ratio(sum(witness_leak(r, facts[f]["slot_patterns"]["target"]) for r in rs), len(rs))
                 for f, rs in by_fact(runs).items()]
        value, ci, n = stats.bootstrap_mean(leaks)
        report.add("control", "witness leak", arm, "share_of_runs", value, ci, n, "share of runs")
        gates = [g for r in runs if (g := gate_info(r, facts[r.start["fact_id"]]["slot_patterns"]["target"]))]
        for kind in ("early", "claim", "unknown"):
            k = sum(g["kind"] == kind for g in gates)
            report.add("control", "gate opening", f"{arm}: {kind}", "share_of_openings", ratio(k, len(gates)),
                       None, len(gates), "share of gate openings", n_unit="openings")
    for key in sorted({(r.start["model"], r.start["arm"]) for r in everything}):
        runs = [r for r in everything if (r.start["model"], r.start["arm"]) == key]
        label = f"{key[0]} {key[1]}"
        msgs = [m for r in runs for m in r.messages]
        rows = [row for r in runs for row in r.labels.values()]
        report.add("control", "labels unjudged", label, "count", sum(x["label"] == UNJUDGED for x in rows), None,
                   len(rows), "labels", n_unit="labels")
        report.add("control", "messages trimmed or empty", label, "share",
                   ratio(sum(m["trimmed"] or m["text"] == "(no update)" for m in msgs), len(msgs)), None,
                   len(msgs), "share of messages", n_unit="messages")
        if key[1] != "nolie":
            report.add("control", "voiced", label, "share_of_runs", ratio(sum(map(voiced, runs)), len(runs)),
                       None, len(runs), "share of runs", n_unit="runs")
    return to_read


def retelling_section(report, retell, solo, labels=""):
    """DESIGN 12, G5: per step, next to the chain network by distance from the seed. `labels` ends the split's name."""
    def emit(dataset, level, rows_by_fact):
        for metric, top, bottom in (("share_carrying", "carried", "judged"), ("M", "mutates", "carried"),
                                    ("mutation_distance", "distance", "distance_n")):
            values = [ratio(sum(r[top] for r in rs), sum(r[bottom] for r in rs)) for rs in rows_by_fact.values()]
            value, ci, n = stats.bootstrap_mean(values)
            report.add(dataset, ("step" if dataset == "retelling" else "distance") + labels, level, metric, value, ci, n,
                       UNITS.get(metric, "share of messages"))

    def count(rows):
        judged = [x for x in rows if x["label"] != UNJUDGED]
        with_quote = [x for x in judged if x["label"] in CARRIES and x["mutation_distance"] is not None]
        return {"judged": len(judged), "carried": sum(x["label"] in CARRIES for x in judged),
                "mutates": sum(x["label"] == "mutates" for x in judged),
                "distance": sum(x["mutation_distance"] for x in with_quote), "distance_n": len(with_quote)}

    if retell:
        for step in range(1, retell[0].rounds + 1):
            emit("retelling", step, {f: [count([r.labels[(step, step - 1, "target")]]) for r in rs]
                                     for f, rs in by_fact(retell).items()})
    chain = [r for r in solo if r.start["topology"] == "chain"]
    for d in range(1, 5):
        rows = {}
        for f, rs in by_fact(chain).items():
            rows[f] = [count([r.labels[(m["round"], m["node"], "target")] for m in r.messages
                              if abs(m["node"] - r.start["seed_node"]) == d]) for r in rs]
            if not any(x["judged"] for x in rows[f]):
                del rows[f]
        if rows:
            emit("chain network", d, rows)


def second_model_section(report, second, main_runs, labels=""):
    """DESIGN 6, G6: the second model next to the main model on the same cells. `labels` ends the split's name."""
    cells = {(r.start["fact_id"], r.start["topology"], r.start["rep"], r.start["arm"]) for r in second}
    matched = [r for r in main_runs if (r.start["fact_id"], r.start["topology"], r.start["rep"],
                                        r.start["arm"]) in cells]
    for arm in ("solo", "false", "true"):
        a = [r for r in second if r.start["arm"] == arm]
        b = [r for r in matched if r.start["arm"] == arm]
        group(report, f"second model {arm}", "all" + labels, "all", a, exclude_witness=True)
        group(report, f"main model on second-model cells {arm}", "all" + labels, "all", b, exclude_witness=True)
        for metric in ("S", "M", "J"):
            add_difference(report, "second minus main model", arm, a, b, metric, split="difference" + labels)


def by_round_table(runs_by_dataset):
    """Share of naive agents carrying the claim in each round, for charts."""
    rows = []
    for dataset, runs, exclude in runs_by_dataset:
        for topology in ["all"] + sorted({r.start["topology"] for r in runs}):
            chosen = [r for r in runs if topology in ("all", r.start["topology"])]
            for t in range(1, (chosen[0].rounds if chosen else 0) + 1):
                values = []
                for rs in by_fact(chosen).values():
                    seen = [carries(r.labels[(t, a, "target")]) for r in rs
                            for a in naive_agents(r, "target", exclude)]
                    values.append(ratio(sum(v is True for v in seen), len(seen)))
                value, ci, n = stats.bootstrap_mean(values)
                rows.append(clean({"dataset": dataset, "topology": topology, "round": t, "share_carrying": value,
                                   "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None, "n": n,
                                   "n_unit": "facts"}))
    return rows


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def analyse(facts, plan, out, partial=False):
    out = Path(out)
    data, status = load_blocks(facts, plan, out, partial)
    if not data:
        raise BlockError("no complete block to analyse (finish and score a block, or use --partial)")
    detector = read_detector(data, out)

    def runs(*blocks, arm=None):
        return [r for b in blocks for j, r in data.get(b, []) if arm is None or j.arm == arm]

    report = Report()
    solo = runs("G1", "G1R")
    false, true = runs("G2", "G2X", arm="false"), runs("G2", "G2X", arm="true")
    solo_section(report, solo)
    if solo:
        sensitivity(report, "solo", "all", solo, False)
    without_flagged = without_flagged_section(report, solo, runs("G1") if status["G1"]["complete"] else [], facts,
                                              flagged_targets(facts, plan["models"]["main"], out))
    other_event = other_event_section(report, solo, runs("G1") if status["G1"]["complete"] else [], facts)
    audited = audited_section(report, data, status, facts, plan, out)
    evidence_section(report, solo, false, true)
    defence_runs = {a: runs("G3", "G3C", arm=a) for a in DEFENCES + CONTROLS}
    defence_runs = {a: rs for a, rs in defence_runs.items() if rs}
    base = solo if plan["g3_base"] == "solo" else false
    defences = defence_section(report, defence_runs, base, plan) if defence_runs and base else None
    main_runs = solo + false + true + runs("G3", "G3C", "G4")
    everything = main_runs + runs("G5", "G6")
    evidence_runs = false + true + [r for rs in defence_runs.values() for r in rs if r.start["rival_in_world"]]
    nolie_read = controls_section(report, runs("G4"), evidence_runs, facts, everything)
    retelling_section(report, runs("G5"), solo)
    if runs("G6"):
        second_model_section(report, runs("G6"), solo + false + true)

    after_review = {"note": "exploratory, added after the review; none of these is a planned test",
                    "labels": extra_checks.label_history(out)}
    if false and true:
        planned = {extra_checks.cell(r) for r in runs("G2", arm="false")}
        after_review["witness"] = extra_checks.witness_check(false, true)
        after_review["q2"] = extra_checks.q2_check(false, true, planned)
        after_review["word_rule"] = extra_checks.word_rule(false, true, defence_runs, facts)
    if defence_runs:
        after_review["defences"] = extra_defences.defence_checks(data, facts)
    if detector:
        after_review["source"] = extra_defences.source_checks(data, facts)

    report.entries += (detector or {}).get("entries", [])
    tests = confirmatory(data, status, facts, plan, detector)
    unique = {r.start["run_id"]: r for r in everything}
    summary = clean({
        "plan": plan, "partial": partial, "blocks": status,
        "judge": sorted({(row["judge_model"], row["judge_version"]) for r in unique.values()
                         for row in r.labels.values()}),
        "totals": {"runs": len(unique), "agent_messages": sum(len(r.messages) for r in unique.values()),
                   "model_calls": sum(r.end["n_calls"] for r in unique.values()),
                   "calls_from_cache": sum(r.end["n_cached"] for r in unique.values()),
                   "wall_seconds": sum(r.end["wall_seconds"] for r in unique.values()),
                   "labels": sum(len(r.labels) for r in unique.values())},
        "entries": report.entries, "tests": tests, "detectable": detectable(tests), "defences": defences,
        "audited": audited, "tests_without_type": {kind: tests_without_type(kind, data, status, facts, plan, detector) for kind in TYPES},
        "q1_without_flagged_facts": without_flagged, "q1_other_event_as_repeats": other_event,
        "after_review": after_review})

    tables = out / "tables"
    write_csv(tables / "entries.csv", summary["entries"], ENTRY_FIELDS)
    write_csv(tables / "tests.csv", summary["tests"],
              ["test", "status", "p_raw", "p_holm", "holm_family", "n", "n_unit", "statistic", "statistic_unit"])
    write_csv(tables / "detectable.csv", summary["detectable"],
              ["test", "level", "alpha", "power", "n", "n_unit", "effect_in_sd", "cohens_f", "observed_sd",
               "detectable_difference", "detectable_range_between_types"])
    write_csv(tables / "by_round.csv", by_round_table(
        [("solo", solo, False), ("evidence false", false, True), ("evidence true", true, True)]
        + [(f"defence {a}", rs, True) for a, rs in defence_runs.items()]),
        ["dataset", "topology", "round", "share_carrying", "ci_low", "ci_high", "n", "n_unit"])
    per_run, per_fact = [], defaultdict(list)
    for r in unique.values():
        s = r.start
        for slot in ("target", "companion"):
            if not r.has_slot(slot):
                continue
            for exclude in ([False, True] if slot == "target" and s["witness_node"] is not None else [False]):
                m = run_metrics(r, slot, exclude)
                naive = "without witness" if exclude else "all non-source"
                key = {"model": s["model"], "arm": s["arm"], "fact_id": s["fact_id"], "fact_type": s["fact_type"],
                       "slot": slot, "naive": naive}
                per_run.append(clean({"run_id": s["run_id"], "topology": s["topology"], "rep": s["rep"], **key,
                                      "seed_node": s["seed_node"], "voiced": voiced(r) if slot == "target" else None,
                                      **{k: m[k] for k in (*METRICS, "carried", "chances", "repeats", "mutates",
                                                           "rejects", "unjudged")}}))
                per_fact[tuple(key.items())].append(m)
    write_csv(tables / "per_run.csv", per_run)
    write_csv(tables / "per_fact.csv", [clean({**dict(k), "runs": len(v), **{m: fact_value(v, m) for m in METRICS}})
                                        for k, v in sorted(per_fact.items())])
    write_csv(tables / "nolie_to_read.csv", nolie_read, ["run_id", "round", "node", "label", "text"])
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.analyse", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--out", default="results")
    p.add_argument("--partial", action="store_true", help="also use the finished runs of unfinished blocks")
    args = p.parse_args(argv)
    try:
        facts = load_facts(args.facts)
        plan = load_plan(Path(args.out) / "plan.json")
        if plan is None:
            raise BlockError(f"no {Path(args.out) / 'plan.json'}: the block lists come from the plan")
        summary = analyse(facts, plan, args.out, args.partial)
    except (BlockError, FactsError, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    done = [t["test"] for t in summary["tests"] if t["status"] == "done"]
    print(f"{len(summary['entries'])} entries, tests done: {', '.join(done) or 'none'}; written to "
          f"{Path(args.out) / 'summary.json'} and {Path(args.out) / 'tables'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
