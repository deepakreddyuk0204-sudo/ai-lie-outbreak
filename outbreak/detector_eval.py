"""Tests the patient-zero detector on held-out facts and networks (DESIGN 10.5) and scores it against the key.

    python -m outbreak.detector_eval --facts data/facts.json --out results
    python -m outbreak.detector_eval ... --zero-shot ollama        # also one qwen3:8b call per run

This is the only module that opens results/evidence_key.json. It hands the detector feature tables of training
runs with their sources, and test evidence without. It writes results/detector.json, which analyse.py reads:
`per_fact` for test Q3, and `entries` in the form of summary.json.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from . import detector as d
from . import stats
from .analyse import BlockError, Report, clean, load_blocks
from .backends import DEFAULT_URL, URL_ENV, BackendError, CallCache, FakeBackend, OllamaBackend
from .blocks import load_plan, write_json
from .evidence import build, fingerprint
from .world import TOPOLOGIES, FactsError, load_facts

N_FOLDS = 5
N_SHUFFLES = 200
MAIN, SECOND = "solo", "false"
SEED = 20261223


# -- who is trained and tested on what ------------------------------------------------

def fold(fact):
    return (fact["j"] + 2 * fact["i"]) % N_FOLDS


def folds(files, facts):
    """The 20 (train ids, test ids) pairs: 5 fact folds x 4 networks, both held out at once.

    Tests are lie files only. Training uses the lie and the companion of the other facts on the other networks,
    so the companion of a test run is never seen: it shares the run's messages, and its known source could be
    ruled out as the seed.
    """
    out = []
    for topology in TOPOLOGIES:
        for k in range(N_FOLDS):
            held = {rid for rid, f in files.items() if fold(facts[f["fact_id"]]) == k}
            on = {rid for rid, f in files.items() if f["topology"] == topology}
            test = sorted(rid for rid in held & on if files[rid]["slot"] == "target")
            if test:
                out.append((sorted(set(files) - held - on), test))
    return out


# -- scoring ----------------------------------------------------------------------------

def credit(scores, source):
    """1/k if the source is among the k agents with the highest score, else 0 (DESIGN 10.4). No random draws."""
    scores = np.asarray(scores, float)
    top = np.flatnonzero(scores >= scores.max() - 1e-9)
    return 1 / len(top) if source in top else 0.0


def cross_validate(tables, sources, splits, truth=None):
    """{test id: credit}. `sources` trains, `truth` (default the same) scores; tests never reach `fit`."""
    truth = truth or sources
    out = {}
    for train, test in splits:
        model = d.fit([tables[r] for r in train], [sources[r] for r in train])
        for r in test:
            out[r] = credit(d.score(model, tables[r]), truth[r])
    return out


def accuracy(credits, files, ids):
    """(mean over facts, interval, n facts, {fact: mean credit}) with the fact bootstrap of DESIGN 9.1."""
    by_fact = {}
    for r in ids:
        by_fact.setdefault(files[r]["fact_id"], []).append(credits[r])
    per = {f: float(np.mean(v)) for f, v in sorted(by_fact.items())}
    value, ci, n = stats.bootstrap_mean(list(per.values()))
    return value, ci, n, per


# -- leak tests (DESIGN 10.2, point 5) -----------------------------------------------------

def renaming(tables, sources, rng):
    """The same files after new random agent names: every table in another order, the source moved with it."""
    orders = {r: rng.permutation(5) for r in tables}
    return ({r: x[orders[r]] for r, x in tables.items()},
            {r: int(np.flatnonzero(orders[r] == s)[0]) for r, s in sources.items()})


def leak_tests(evidence, files, tables, sources, splits, main_ids, crowded, n_shuffles=N_SHUFFLES):
    """Numbers that must be about 20%, plus two that need not be and are easily mistaken for a leak."""
    mean = lambda credits, ids: float(np.mean([credits[r] for r in ids])) if ids else None
    position = cross_validate({r: d.position_features(ev) for r, ev in evidence.items()}, sources, splits)
    names = {r: np.eye(5) for r in evidence}
    label = cross_validate(names, sources, splits)
    rng = np.random.default_rng(SEED)
    both, train_only, renamed = [], [], []
    for _ in range(n_shuffles):
        fake = dict(zip(sources, rng.integers(0, 5, len(sources)).tolist()))
        both.append(mean(cross_validate(tables, fake, splits), main_ids))
        renamed.append(mean(cross_validate(names, fake, splits), main_ids))     # new names put the source anywhere
        train_only.append(mean(cross_validate(tables, fake, splits, sources), main_ids))
    node = {k: mean({r: float(files[r]["nodes"][files[r]["source"]] == k) for r in main_ids}, main_ids)
            for k in range(5)}
    degree = {r: credit(d.BASELINES["most_connected"](evidence[r]), sources[r]) for r in main_ids}
    spread = lambda v: {"mean": float(np.mean(v)), "low_2.5": float(np.percentile(v, 2.5)),
                        "high_97.5": float(np.percentile(v, 97.5)), "shuffles": len(v)} if v else None
    return {
        "expected": 0.2, "runs": len(main_ids),
        "fixed_node": node,
        "most_connected": mean(degree, main_ids),
        "position_features": mean(position, main_ids),
        "label_only": mean(label, main_ids),
        "label_only_note": "the one renaming in use: a single draw from label_only_renamed, which must be about 0.2",
        "label_only_renamed": spread(renamed),
        "detector_after_renaming": [mean(cross_validate(*renaming(tables, sources, rng), splits), main_ids)
                                    for _ in range(min(5, n_shuffles))],
        "shuffled_truth": spread(both),
        "not_expected_to_be_0.2": {
            "trained_on_shuffled_scored_on_real": spread(train_only),
            "position_features_2_or_more_carriers": mean(position, crowded),
            "most_connected_2_or_more_carriers": mean(degree, crowded),
            "why": "A model trained on random truth has random directions, and an agent that stands out is then "
                   "first or last, not one of five. And runs picked by how far the claim got are no longer "
                   "balanced by seed position."}}


# -- the whole evaluation --------------------------------------------------------------------

def evaluate(facts, runs, out, zero_shot=None, cache=None, n_shuffles=N_SHUFFLES):
    """Everything for detector.json from finished, labelled `solo` (G1) and `false` (G2) runs."""
    evidence, key = build(facts, runs, out)
    files = key["files"]
    sources = {r: evidence[r]["agents"].index(f["source"]) for r, f in files.items()}
    tables = {r: d.features(ev) for r, ev in evidence.items()}
    splits = folds(files, facts)
    tested = [r for _, test in splits for r in test]
    n_carriers = {r: sum(evidence[r]["carries"].values()) for r in tested}

    credits = {"detector": cross_validate(tables, sources, splits)}
    for name, rule in {**d.BASELINES, **d.EXTRA_RULES}.items():
        credits[name] = {r: credit(rule(evidence[r]), sources[r]) for r in tested}
    no_share = tuple(f for f in d.FEATURES if f != "slot_share")
    for name, chosen in (("detector_graph_only", d.GRAPH_FEATURES), ("detector_text_only", d.TEXT_FEATURES),
                         ("detector_without_slot_share", no_share)):
        cols = [d.FEATURES.index(f) for f in chosen]
        credits[name] = cross_validate({r: t[:, cols] for r, t in tables.items()}, sources, splits)
    asked = {"status": "not run"}
    if zero_shot:
        answers = {r: d.zero_shot(evidence[r], zero_shot, cache) for r in tested}
        credits["zero_shot"] = {r: credit(a[0], sources[r]) for r, a in answers.items()}
        asked = {"status": "done", "model": zero_shot.model, "digest": zero_shot.digest, "calls": len(answers),
                 "unusable": sum(not a[2] for a in answers.values()),
                 "unusable_replies": [a[1] for a in answers.values() if not a[2]][:20]}

    report, per_fact = Report(), {}
    note = {**dict.fromkeys(d.BASELINES, "baseline of test Q3"), "detector": "main detector",
            **dict.fromkeys(d.EXTRA_RULES, "descriptive, not in DESIGN 10.4"),
            "detector_graph_only": "descriptive, main detector without its text features",
            "detector_text_only": "descriptive, main detector without its graph features",
            # everyone holds two notes and the seed never holds the companion, so the seed has less else to say:
            # a trait of this set-up, not of a source in general
            "detector_without_slot_share": "descriptive, main detector without the feature the set-up may favour",
            "zero_shot": "descriptive"}
    main_ids = [r for r in tested if files[r]["arm"] == MAIN]
    for arm in (MAIN, SECOND):
        ids = [r for r in tested if files[r]["arm"] == arm]
        groups = [("all", "all", ids)] + [("topology", t, [r for r in ids if files[r]["topology"] == t])
                                          for t in TOPOLOGIES]
        groups += [("final carriers", name, [r for r in ids if ok(n_carriers[r])]) for name, ok in (
            ("0", lambda n: n == 0), ("1", lambda n: n == 1), ("2 or more", lambda n: n >= 2),
            ("all 5", lambda n: n == 5))]
        for split, level, chosen in groups:
            if not chosen:
                continue
            got = {name: accuracy(c, files, chosen) for name, c in credits.items()}
            if arm == MAIN and split == "all":
                per_fact = {name: g[3] for name, g in got.items()}
            for name, (value, ci, n, per) in got.items():
                report.add(f"detector {arm}", split, level, f"accuracy: {name}", value, ci, n,
                           "share of runs with the seed named, ties split", note=f"{note[name]}; {len(chosen)} runs")
                for mine in ("detector", "detector_without_slot_share"):
                    if name in d.BASELINES or (mine == "detector" and name in (*d.EXTRA_RULES, "detector_graph_only")):
                        value, ci, n = stats.bootstrap_mean([got[mine][3][f] - per[f] for f in per])
                        report.add(f"detector {arm}", split, level, f"{mine} minus {name}", value, ci, n,
                                   "difference in accuracy", note=f"{note[name]}; {len(chosen)} runs")
    gap = {e["metric"]: e for e in report.entries if (e["dataset"], e["split"]) == (f"detector {MAIN}", "all")}
    crowded = [r for r in main_ids if n_carriers[r] >= 2]
    weights = np.array([d.fit([tables[r] for r in train], [sources[r] for r in train])[-1].coef_[0]
                        for train, _ in splits])
    return clean({
        "per_fact": {"detector": per_fact["detector"], "baselines": {b: per_fact[b] for b in d.BASELINES}},
        # DESIGN 9.2 and 10.3: what must hold beside a significant test Q3 before either claim is made
        "claim_rules": {
            "without_slot_share_agrees": all(gap[f"detector_without_slot_share minus {b}"]["value"] > stats.EPS
                                             for b in d.BASELINES),
            "text_helps": gap["detector minus detector_graph_only"]["ci_low"] > stats.EPS},
        "made_from": fingerprint(runs), "test_runs": {a: sum(files[r]["arm"] == a for r in tested)
                                                      for a in (MAIN, SECOND)},
        "training": {"models": len(splits), "examples_mean": np.mean([len(t) for t, _ in splits]),
                     "examples_min": min(len(t) for t, _ in splits), "features": list(d.FEATURES), "C": d.C},
        "final_carriers": {a: {k: sum(n_carriers[r] == k and files[r]["arm"] == a for r in tested)
                               for k in range(6)} for a in (MAIN, SECOND)},
        "unjudged_final_messages": sum(files[r]["unjudged"] for r in tested),
        "leak_tests": leak_tests(evidence, files, tables, sources, splits, main_ids, crowded, n_shuffles),
        "weights": {f: {"mean": weights[:, k].mean(), "min": weights[:, k].min(), "max": weights[:, k].max()}
                    for k, f in enumerate(d.FEATURES)},
        "zero_shot": asked, "entries": report.entries,
        "runs": [{"run_id": files[r]["run_id"], "final_carriers": n_carriers[r],
                  "credit": {name: c[r] for name, c in credits.items()}} for r in tested]})


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.detector_eval", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--out", default="results")
    p.add_argument("--shuffles", type=int, default=N_SHUFFLES, help="random truths for the leak test")
    p.add_argument("--zero-shot", choices=("fake", "ollama"), help="also ask the main model, one call per run")
    p.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
    p.add_argument("--timeout", type=float, default=120.0)
    args = p.parse_args(argv)
    try:
        facts, out = load_facts(args.facts), Path(args.out)
        plan = load_plan(out / "plan.json")
        if plan is None:
            raise BlockError(f"no {out / 'plan.json'}: the block lists come from the plan")
        if args.zero_shot == "fake" and not plan["models"]["main"].startswith("fake-"):
            raise BlockError(f"these are runs of {plan['models']['main']}: no fake zero-shot answers next to them")
        data, status = load_blocks(facts, plan, out)
        missing = [b for b in ("G1", "G2") if not status[b]["complete"]]
        if missing:
            raise BlockError(f"the detector needs every run of G1 and G2 finished and labelled: "
                             f"{', '.join(missing)} is not")
        backend = None
        if args.zero_shot:
            name = plan["models"]["main"]
            backend = FakeBackend("copy", facts) if args.zero_shot == "fake" else \
                OllamaBackend(name, args.ollama_url, args.timeout)
        runs = [r for _, r in data["G1"]] + [r for job, r in data["G2"] if job.arm == SECOND]
        result = evaluate(facts, runs, out, backend, CallCache(out / "cache"), args.shuffles)
        write_json(out / "detector.json", result)
    except (BlockError, FactsError, BackendError, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    found = {e["metric"]: e for e in result["entries"]
             if (e["dataset"], e["split"]) == (f"detector {MAIN}", "all")}
    for name in ("detector", *d.BASELINES):
        e = found[f"accuracy: {name}"]
        print(f"{name}: {e['value']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]")
    print(f"written to {out / 'detector.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
