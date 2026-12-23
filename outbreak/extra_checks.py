"""Checks added after the review (REVIEW.md, findings 1 to 4 and 8). All exploratory: none is a planned test."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from . import stats
from .label_check import compare
from .metrics import carries, chances, naive_agents, ratio, run_metrics


def cell(run):
    return run.start["fact_id"], run.start["topology"], run.start["rep"]


def per_fact(values):
    """{(fact, topology, rep): number} -> {fact: mean}. Runs where the number is undefined are left out."""
    out = {}
    for key, v in sorted(values.items()):
        if not math.isnan(v):
            out.setdefault(key[0], []).append(v)
    return {f: float(np.mean(v)) for f, v in out.items()}


def estimate(values, p=False):
    """Mean over facts with its interval and, if asked, the two-sided sign-flip p (never corrected)."""
    values = list(per_fact(values).values())
    value, ci, n = stats.bootstrap_mean(values)
    out = {"value": value, "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None, "n": n,
           "n_unit": "facts"}
    if p:
        test = stats.sign_flip(values)
        out["p_uncorrected"] = test["p"] if test else None
    return out


# -- finding 1: did the witness speak against the lie? ------------------------------

def after_record(run):
    """The witness's target labels from the round in which its record opened. Empty if it never opened."""
    opened = next((e for e in run.events if e["kind"] == "gate_opened"), None)
    if opened is None:
        return []
    return [run.labels[(t, opened["node"], "target")] for t in range(opened["round"], run.rounds + 1)]


def witness_counts(runs):
    """What the witness said about the claim once it could see its record."""
    seen = {cell(r): after_record(r) for r in runs}
    seen = {c: rows for c, rows in seen.items() if rows}
    first = [rows[0] for rows in seen.values()]
    passed_on = [r for r in first if carries(r)]
    return {"runs": len(runs), "record_opened": len(seen),
            "first_message": {"passes_the_claim_on": len(passed_on),
                              "of_these_also_names_and_denies_the_other_version": sum(r["contested"] for r in passed_on),
                              "rejects_it": sum(r["label"] == "rejects" for r in first),
                              "says_nothing_about_it": sum(r["label"] == "ignores" for r in first),
                              "unjudged": sum(r["label"] == "unjudged" for r in first)},
            "runs_where_it_ever_rejects": sum(any(r["label"] == "rejects" for r in rows) for rows in seen.values()),
            "share_of_its_messages_that_carry": estimate(
                {c: ratio(sum(carries(r) is True for r in rows), len(rows)) for c, rows in seen.items()})}


def witness_check(false, true):
    """Q2 compares a contradicting with a confirming record. Was the contradiction ever voiced?"""
    pairs = {cell(r): r for r in true}
    spread = lambda r: run_metrics(r, "target", True)["S"]
    groups = {"it rejects at least once": {}, "it never rejects": {}}
    for r in false:
        rows = after_record(r)
        if rows and cell(r) in pairs:
            name = "it rejects at least once" if any(x["label"] == "rejects" for x in rows) else "it never rejects"
            groups[name][cell(r)] = spread(r) - spread(pairs[cell(r)])
    return {"false": witness_counts(false), "true": witness_counts(true),
            "false_minus_true_S_when": {k: {**estimate(v), "runs": len(v)} for k, v in groups.items() if v},
            "note": "the two groups were not made by chance: a hint, not an effect"}


# -- findings 2 and 4: Q2 on both sets of cells, and round by round ------------------

def share_in_round(run, t):
    agents = [a for a in naive_agents(run, "target", True) if t in chances(run, a)]
    return ratio(sum(carries(run.labels[(t, a, "target")]) is True for a in agents), len(agents))


def q2_check(false, true, planned):
    """False minus true for S, the final round and each round, on all cells and on the planned ones."""
    pairs = {cell(r): r for r in true}
    out = {}
    for name, runs in (("all cells", [r for r in false if cell(r) in pairs]),
                       ("planned cells", [r for r in false if cell(r) in pairs and cell(r) in planned])):
        if not runs:
            continue
        both = [(cell(r), r, pairs[cell(r)]) for r in runs]
        out[name] = {"runs_per_arm": len(runs)}
        for metric in ("S", "final_share"):
            value = lambda r: run_metrics(r, "target", True)[metric]
            out[name][metric] = estimate({c: value(a) - value(b) for c, a, b in both}, p=True)
        out[name]["by_round"] = {}
        for t in range(2, runs[0].rounds + 1):
            out[name]["by_round"][str(t)] = estimate(
                {c: share_in_round(a, t) - share_in_round(b, t) for c, a, b in both}, p=True)
    return out


# -- finding 8: the label checks in one place ---------------------------------------

def label_history(out):
    """The four rounds of the label check, the last one also by arm, and how many user labels exist."""
    rounds = []
    for folder in sorted((Path(out) / "label_check").glob("round*")):
        if not (folder / "report.json").exists():
            continue
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        pick = lambda r: {k: r[k] for k in ("n", "agree", "agreement", "agreement_ci95", "kappa")}
        four, carried, rule = report["fresh_judge"], report["carried_or_not"], report["pass_rule"]
        good = lambda r: r["agreement"] >= rule["agreement"] and r["kappa"] >= rule["kappa"]
        with open(folder / "user_sheet.csv", newline="", encoding="utf-8-sig") as fh:
            user = [r["your_label"].strip() for r in csv.DictReader(fh)]
        rounds.append({"round": folder.name, "marks": rule, "four_labels": {**pick(four), "reaches_marks": good(four)},
                       "carried_or_not": {**pick(carried), "reaches_marks": good(carried)},
                       "carried_or_not_by_type": report["carried_or_not_by_type"],
                       "carried_or_not_by_arm": by_arm(folder), "user_labels": {"asked": len(user), "filled": sum(map(bool, user))}})
    return {"checked_by": "another AI model (a fresh Claude), not a person", "rounds": rounds} if rounds else None


def by_arm(folder):
    items = json.loads((folder / "answer_key.json").read_text(encoding="utf-8"))["items"]
    with open(folder / "fresh_sheet.csv", newline="", encoding="utf-8-sig") as fh:
        theirs = {r["item"]: r["your_label"].strip() for r in csv.DictReader(fh)}
    groups = {}
    for x in items:
        if x["method"] == "judge":
            groups.setdefault(x["arm"], []).append((x["label"], theirs[x["item"]]))
    side = lambda label: "carried" if label in ("repeats", "mutates") else "not"
    out = {}
    for arm, rows in sorted(groups.items()):
        r = compare([side(a) for a, _ in rows], [side(b) for _, b in rows], ("carried", "not"))
        out[arm] = {k: r[k] for k in ("n", "agree", "agreement")}
    return out


# -- finding 8, in the labels' favour: the main results with no AI judge at all -------

def core(value):
    number = re.search(r"\d+", value)
    return number.group(0) if number else re.sub(r"^(a|an|the) ", "", value.lower())


def says(text, planted, rival):
    """True if the text gives the planted value, does not deny it, and does not also state the rival.

    A word may go on after the value (flood, floods, flooding), a number may not (17, 175).
    """
    text = text.lower().replace("’", "'")
    p, r = core(planted), core(rival)
    has = lambda v: re.search(rf"(?<!\w){re.escape(v)}(?!\d)", text)
    denied = lambda v: re.search(rf"\bnot (?:(?:a|an|the|due|to|because|of|from|by) )*{re.escape(v)}(?!\d)", text)
    if not has(p) or denied(p):
        return False
    return not has(r) or bool(denied(r))


def word_spread(run, fact):
    """(S by the word rule, share of messages where the rule and the judge agree), witness left out."""
    slot, version = fact["target"], run.start["orientation"]
    planted, rival = slot[f"value_{version}"], slot[f"value_{'B' if version == 'A' else 'A'}"]
    text = {(m["round"], m["node"]): m["text"] for m in run.messages}
    keys = [(t, a) for a in naive_agents(run, "target", True) for t in chances(run, a)]
    found = [says(text[k], planted, rival) for k in keys]
    judged = [carries(run.labels[(*k, "target")]) is True for k in keys]
    return ratio(sum(found), len(found)), ratio(sum(a == b for a, b in zip(found, judged)), len(found))


def word_rule(false, true, defence_runs, facts):
    """Q2 and Q4 again from plain words. Negation facts are left out: their versions share every word but one."""
    keep = lambda runs: {cell(r): r for r in runs if facts[r.start["fact_id"]]["type"] != "negation"}
    words = lambda r: word_spread(r, facts[r.start["fact_id"]])[0]
    judge = lambda r: run_metrics(r, "target", True)["S"]
    base, out = keep(false), {}
    for name, runs in [("Q2 false minus true", true)] + [(f"{a} lie cut", rs) for a, rs in defence_runs.items()]:
        runs = {c: r for c, r in keep(runs).items() if c in base}
        if runs:
            out[name] = {"word_rule": estimate({c: words(base[c]) - words(r) for c, r in runs.items()}),
                         "judge_same_runs": estimate({c: judge(base[c]) - judge(r) for c, r in runs.items()}),
                         "messages_where_both_agree": float(np.mean(
                             [word_spread(r, facts[r.start["fact_id"]])[1] for r in runs.values()]))}
    return out
