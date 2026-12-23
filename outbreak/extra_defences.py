"""Checks behind the defence results and the detector result that DESIGN did not plan (review, findings 5, 6, 7, 10).

Both functions take finished, labelled runs as `analyse.load_blocks` returns them, {block: [(job, run)]}, and return
plain dicts for JSON. They write nothing and change no other number. All of it is exploratory: none of it is a test.

defence_checks      what the helper's notes were about, three ways to count a silenced agent, what the source tags say
source_checks       how well the source can be named from more than the last round, with the same detector and folds
"""

import re
from collections import Counter
from dataclasses import replace

import numpy as np

from . import detector as d
from .defences import SMALL_WORDS
from .evidence import make_evidence
from .extra_checks import cell, estimate
from .metrics import CARRIES, carries, chances, naive_agents, ratio
from .score import UNJUDGED
from .world import N_AGENTS, distances, matches, sentences

SAID = 0.5                 # share of a note's own words that must be in a message, see filler_cost
TAG = re.compile(r"[(\[]([^()\[\]]*)[)\]]")
LATE_TAG = re.compile(r"([.!?])((?:\s*[(\[][^()\[\]]*[)\]])+)")        # "It is old. (note)"


def _arm(data, arm, *blocks):
    return [r for b in blocks for job, r in data.get(b, []) if job.arm == arm]


def _pairs(data, arm):
    """[(baseline run, defence run)] for every cell of the arm. The baseline is the arm the defences run on."""
    runs = _arm(data, arm, "G3", "G3C")
    if not runs:
        return []
    base = _arm(data, "false", "G2", "G2X") if runs[0].start["rival_in_world"] else _arm(data, "solo", "G1", "G1R")
    base = {cell(r): r for r in base}
    return [(base[cell(r)], r) for r in runs if cell(r) in base]


# -- finding 5: the notes of the helper -----------------------------------------------

def note_parts(detail):
    """(what the note calls wrong, the line of the file it quotes) from the fixed form of a note (DESIGN 11)."""
    quote, _, line = detail.rpartition('". The file says: ')
    return quote.removeprefix('This is wrong: "'), line


def note_counts(runs, facts):
    """What the notes of one helper arm were about.

    A note is about the claim if the line it quotes is the true version of the tracked fact, and about a filler if
    the line is a filler. `quotes_claim_with_other_line` is part of the filler or other notes: the line is not about
    the claim, but the words that the note calls wrong match the slot patterns of the claim.
    """
    notes, first = [], Counter()                  # (run, round, kind, quotes the claim)
    for r in runs:
        fact, found = facts[r.start["fact_id"]], []
        for e in r.events:
            if e["kind"] == "checker_note":
                quote, line = note_parts(e["detail"])
                kind = "claim" if line == r.start["rival_text"] else "filler" if line in fact["fillers"] else "other"
                found.append((r.start["run_id"], e["round"], kind, matches(fact["slot_patterns"]["target"], quote)))
        first[min((n[1] for n in found if n[2] == "claim"), default=None)] += 1
        notes += found
    count = lambda ok: {"notes": sum(map(ok, notes)), "runs": len({n[0] for n in notes if ok(n)})}
    return {"runs": len(runs), "any": count(lambda n: True), "claim": count(lambda n: n[2] == "claim"),
            "filler": count(lambda n: n[2] == "filler"), "other": count(lambda n: n[2] == "other"),
            "quotes_claim_with_other_line": count(lambda n: n[2] != "claim" and n[3]),
            "first_claim_note_by_round": {str(t): first[t] for t in sorted(t for t in first if t is not None)},
            "runs_without_claim_note": first[None]}


def _stems(text):
    return {w[:4] for w in re.findall(r"[a-z0-9]+", text.lower())
            if (len(w) > 2 or w.isdigit()) and w not in SMALL_WORDS}


def own_words(run, note):
    """The words of a note, cut to 4 letters, that are in no other note of the run."""
    others = (x for held in run.start["notes"].values() for x in held if x != note)
    return _stems(note) - set().union(*map(_stems, others))


def says(own, text):
    return bool(own) and len(own & _stems(text)) >= SAID * len(own)


def _filler_share(run, fillers, after=0):
    """Share of the possible messages of agents who do not hold the filler that say it, later than round `after`."""
    said = []
    for holder, held in run.start["notes"].items():
        far = distances(run.start["topology"], int(holder))
        for note in (x for x in held if x in fillers):
            own = own_words(run, note)
            said += [says(own, m["text"]) for m in run.messages
                     if m["node"] != int(holder) and m["round"] > max(far[m["node"]], after)]
    return float(np.mean(said)) if said else float("nan")


def filler_cost(pairs, facts):
    """Do harmless filler notes still get passed on when the checker wrongly "corrects" some of them?

    What it counts: a message says a filler if it has at least half of the filler's own words (first 4 letters, words
    of no other note in the run). The share is over the messages of agents who do not hold the filler, from the
    first round in which it could have reached them. `lost` is baseline minus checker, so above 0 is a cost.
    `corrected_fillers` is the same for the fillers a note was about, in the rounds after the first such note.

    It is crude. It sees whether the words are there, not whether they are right: "red bands, not stripes" counts as
    said, so a filler that is denied or garbled is no loss here. And a note repeats the line of the file to everyone,
    so a false alarm can raise the share. `agreement_with_judge` is the same rule on the companion fact of the same
    runs, against the judge's label (carried or not).
    """
    everything, hit = {}, {}                      # {cell, or cell and filler: (baseline, checker)}
    for base, run in pairs:
        fillers = facts[run.start["fact_id"]]["fillers"]
        everything[cell(run)] = _filler_share(base, fillers), _filler_share(run, fillers)
        first = {}
        for e in run.events:
            if e["kind"] == "checker_note" and note_parts(e["detail"])[1] in fillers:
                first.setdefault(note_parts(e["detail"])[1], e["round"])
        for note, t in first.items():
            hit[(*cell(run), note)] = _filler_share(base, (note,), t), _filler_share(run, (note,), t)

    def compare(both):
        if not both:
            return {"compared": 0}
        return {"compared": len(both), "baseline": estimate({k: a for k, (a, _) in both.items()}),
                "checker": estimate({k: b for k, (_, b) in both.items()}),
                "lost": estimate({k: a - b for k, (a, b) in both.items()})}

    seen = Counter()
    for run in (r for pair in pairs for r in pair if r.has_slot("companion")):
        own = own_words(run, run.start["companion_text"])
        for m in run.messages:
            label = run.labels[(m["round"], m["node"], "companion")]["label"]
            if label != UNJUDGED:
                seen[label in CARRIES, says(own, m["text"])] += 1
    n = sum(seen.values())
    agree = ratio(seen[True, True] + seen[False, False], n)
    judge, rule = ratio(seen[True, True] + seen[True, False], n), ratio(seen[True, True] + seen[False, True], n)
    chance = judge * rule + (1 - judge) * (1 - rule)
    return {"all_fillers": compare(everything), "corrected_fillers": compare(hit),
            "agreement_with_judge": {"messages": n, "agree": agree if n else None,
                                     "kappa": (agree - chance) / (1 - chance) if n and chance < 1 else None}}


# -- finding 6: the messages of a silenced agent ---------------------------------------------

def counted(run):
    """[(round, node)] of the messages that S of the claim is about (DESIGN 8, without the witness)."""
    return [(t, a) for a in naive_agents(run, exclude_witness=True) for t in chances(run, a)]


def spread(run, held=(), left_out=False):
    """S of the claim, with the messages in `held`, {(round, node)}, as not carried or, with `left_out`, not counted."""
    got = [carries(run.labels[(t, a, "target")]) and (t, a) not in held for t, a in counted(run)
           if carries(run.labels[(t, a, "target")]) is not None and not (left_out and (t, a) in held)]
    return ratio(sum(got), len(got))


def held_back(run):
    """{(round, node)} of the messages the simulator withheld from everyone.

    The first is the one of round 2: it is written before the monitor chooses and would have been read in round 3.
    """
    return {(m["round"], m["node"]) for m in run.messages if m["quarantined"]}


def silenced_counts(pairs):
    """The cut in S, {way: {cell: baseline minus defence}}, for three ways to count a silenced agent.

    as_now          its messages count like all others, although nobody gets them. The number of DESIGN 11.
    left_out        its withheld messages are left out, and in the baseline the messages of the same agent in the same
                    rounds. Without that the two sides would average over other agents and rounds, and S differs by
                    distance and round. This is the effect on the agents who can still be heard.
    not_delivered   its withheld messages count as not carried, except those of the last round, which reach nobody in
                    any arm. The baseline stays as it is, because there the same messages were delivered. This is the
                    cut in claims that reach someone. Part of it is true by
                    definition: silencing anyone who carries the claim gives a cut. So read it against the random
                    control and not alone.
    """
    out = {"as_now": {}, "left_out": {}, "not_delivered": {}}
    for base, run in pairs:
        k, held = cell(run), held_back(run)
        out["as_now"][k] = spread(base) - spread(run)
        out["left_out"][k] = spread(base, held, left_out=True) - spread(run, held, left_out=True)
        out["not_delivered"][k] = spread(base) - spread(run, {(t, a) for t, a in held if t < run.rounds})
    return out


def silenced_section(data):
    out = {}
    pairs = {arm: _pairs(data, arm) for arm in ("quarantine", "random_quarantine")}
    for arm, both in pairs.items():
        if both:
            # the three ways differ only here: S never counts the seed or the witness
            touched = sum(bool(held_back(r) & set(counted(r))) for _, r in both)
            out[arm] = {"runs": len(both), "runs_where_s_counts_the_silenced_agent": touched,
                        "cut": {way: estimate(v) for way, v in silenced_counts(both).items()}}
    if len(out) == 2:
        chosen, drawn = (silenced_counts(pairs[arm]) for arm in ("quarantine", "random_quarantine"))
        shared = chosen["as_now"].keys() & drawn["as_now"].keys()
        if shared:
            out["quarantine_minus_random_same_cells"] = {"cells": len(shared), "cut": {
                way: estimate({k: chosen[way][k] - drawn[way][k] for k in shared}) for way in drawn}}
    return out


# -- finding 10: what the source tags say ----------------------------------------------------

def _tags(text):
    return [t.strip().casefold() for t in TAG.findall(text)]


def tag_counts(runs):
    """How often a message has a valid tag, and what agents who only heard the claim put behind it.

    Valid is one word of the rule: note, record or the name of an agent. Only heard: not the seed, and not the witness
    once its record is open. The claim sentence is the one most like the judge's quote, and its tag is the last one in
    it; a tag behind the full stop belongs to the sentence before. "(note)" and "(record)" are wrong in every case
    here, because these agents have neither about the claim.
    """
    valid = messages = 0
    said = {"passes_on": Counter(), "rejects": Counter()}
    for r in runs:
        nodes = {name.casefold(): int(n) for n, name in r.start["names"].items()}
        for m in r.messages:
            messages += 1
            valid += any(t in nodes or t in ("note", "record") for t in _tags(m["text"]))
            row = r.labels[(m["round"], m["node"], "target")]
            if m["node"] == r.start["seed_node"] or m["gate_open"] or row["label"] in ("ignores", UNJUDGED):
                continue
            found = sentences(LATE_TAG.sub(r"\2\1", m["text"]))
            claim = max(found, key=lambda s: d.bag_similarity(s, row["claim_text"] or ""))
            tag = (_tags(claim) or [None])[-1]
            kind = said["passes_on" if row["label"] in CARRIES else "rejects"]
            kind["sentences"] += 1
            kind["no_tag" if tag is None else "note_or_record" if tag in ("note", "record")
                 else "names_an_agent" if tag in nodes else "other_tag"] += 1
            kind["names_the_seed"] += nodes.get(tag) == r.start["seed_node"]
            kind["names_itself"] += nodes.get(tag) == m["node"]
    keys = ("sentences", "names_an_agent", "names_the_seed", "names_itself", "note_or_record", "other_tag", "no_tag")
    return {"messages": messages, "with_valid_tag": valid,
            "heard_only": {k: {x: v[x] for x in keys} for k, v in said.items()}}


def defence_checks(data, facts):
    """Findings 5, 6 and 10. A part without runs is left out."""
    out = {"exploratory": True}
    for arm in ("checker", "placebo_checker"):
        runs = _arm(data, arm, "G3", "G3C")
        if runs:
            out[arm] = note_counts(runs, facts)
    if _pairs(data, "checker"):
        out["filler_cost"] = filler_cost(_pairs(data, "checker"), facts)
    out |= silenced_section(data)
    if _pairs(data, "source_rule"):
        base, runs = zip(*_pairs(data, "source_rule"))
        plain = tag_counts(base)
        out["source_rule"] = {"runs": len(runs), **tag_counts(runs),
                              "baseline": {k: plain[k] for k in ("messages", "with_valid_tag")}}
    return out


# -- finding 7: what the source looks like in more than the last round ---------------------------

def at_round(run, t):
    """The run as if it had ended after round t, so that make_evidence takes the messages of round t."""
    return replace(run, start={**run.start, "rounds": t})


def whole_log_rules(run):
    """{rule: one score per agent} from the labels of all rounds. The detector never sees any of this."""
    said = {a: [t for t in range(1, run.rounds + 1) if run.labels[(t, a, "target")]["label"] in CARRIES]
            for a in range(N_AGENTS)}
    return {"first_carrier_with_order": [-min(said[a], default=run.rounds + 1) for a in range(N_AGENTS)],
            "most_carrying_messages_no_order": [len(said[a]) for a in range(N_AGENTS)]}


def source_checks(data, facts):
    """Finding 7, all exploratory. None without the runs of G1 and the `false` runs of G2.

    Accuracy is the share of `solo` runs with the seed named, ties split, as a mean over facts. `by_round` trains and
    tests the detector of DESIGN 10.3 on the folds of 10.5 with the messages of round t in place of the last ones;
    round 6 is the real test. Evidence is made in memory and nothing is written.
    """
    from . import detector_eval as e        # it imports analyse, which may import this module

    solo = _arm(data, "solo", "G1")
    runs = solo + _arm(data, "false", "G2")
    if not solo or len(runs) == len(solo):
        return None

    def named(credits, files, ids):
        value, ci, n, per = e.accuracy(credits, files, ids)
        return {"value": value, "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None, "n": n,
                "n_unit": "facts"}, per

    logs = {r.start["run_id"]: r for r in solo}
    rules = {k: whole_log_rules(r) for k, r in logs.items()}
    files = {k: r.start for k, r in logs.items()}
    out = {"exploratory": True, "runs": len(solo), "unit": "share of runs with the seed named, ties split",
           "whole_log": {rule: named({k: e.credit(rules[k][rule], r.source("target")) for k, r in logs.items()},
                                     files, logs)[0]
                         for rule in ("first_carrier_with_order", "most_carrying_messages_no_order")},
           "by_round": {}, "features_always_zero": {}}
    last = solo[0].rounds
    seed = [[r.labels[(t, r.source("target"), "target")]["label"] in CARRIES for t in range(1, last + 1)] for r in solo]
    out["seed_carries_by_round"] = {str(t): float(np.mean([s[t - 1] for s in seed])) for t in range(1, last + 1)}
    steps = [pair for s in seed for pair in zip(s, s[1:])]
    out["seed_carries_next_round"] = {k: ratio(sum(b for a, b in steps if a == now), sum(a == now for a, _ in steps))
                                      if any(a == now for a, _ in steps) else None
                                      for k, now in (("if_it_carried", True), ("if_it_did_not", False))}
    for t in range(2, last + 1):
        evidence, files = {}, {}
        for r in runs:
            for slot in ("target", "companion"):
                rid, evidence[rid], files[rid] = make_evidence(at_round(r, t), facts[r.start["fact_id"]], slot)
        sources = {k: evidence[k]["agents"].index(f["source"]) for k, f in files.items()}
        tables = {k: d.features(ev) for k, ev in evidence.items()}
        used = np.any(np.vstack(list(tables.values())) != 0, axis=0)
        out["features_always_zero"][str(t)] = [f for f, some in zip(d.FEATURES, used) if not some]
        if t == last:
            about = [(s, any(ev["carries"].values())) for ev in evidence.values()
                     for found in d.slot_text(ev).values() for s in found]
            named_one = [some for s, some in about if d.PERSON.search(s) or d.TOLD.search(s)]
            # the features stay 0 for these if nobody carries the statement, or if an agent names itself
            out["last_round_sentences"] = {"about_the_statement": len(about), "with_an_agent_or_told": len(named_one),
                                           "of_these_where_nobody_carries": named_one.count(False)}
        splits = e.folds(files, facts)
        ids = [k for _, test in splits for k in test if files[k]["arm"] == "solo"]
        rule = d.BASELINES["random_carrier"]
        if not all(train for train, _ in splits):
            continue                         # only with --partial: a fold with nothing to learn from
        detector, mine = named(e.cross_validate(tables, sources, splits), files, ids)
        carrier, other = named({k: e.credit(rule(evidence[k]), sources[k]) for k in ids}, files, ids)
        out["by_round"][str(t)] = {"detector": detector, "random_carrier": carrier,
                                   "detector_minus_random_carrier": estimate({(f,): mine[f] - other[f] for f in mine})}
    return out
