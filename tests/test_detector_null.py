"""With no signal at all in who carries or how they write, the detector does not beat the baselines."""

import numpy as np
import pytest

from outbreak import analyse
from outbreak import detector as d
from outbreak import detector_eval as e
from outbreak.evidence import make_evidence
from synthetic import FACTS, make_runs


def per_fact(seed):
    """The numbers of test Q3 for one draw, without the rest of the report."""
    made = [make_evidence(r, FACTS[r.start["fact_id"]], slot, "test") for r in make_runs(seed)
            for slot in ("target", "companion")]
    evidence, files = {r: ev for r, ev, _ in made}, {r: key for r, _, key in made}
    sources = {r: ev["agents"].index(files[r]["source"]) for r, ev in evidence.items()}
    splits = e.folds(files, FACTS)
    ids = [r for _, test in splits for r in test if files[r]["arm"] == "solo"]
    credits = {"detector": e.cross_validate({r: d.features(ev) for r, ev in evidence.items()}, sources, splits)}
    for name, rule in d.BASELINES.items():
        credits[name] = {r: e.credit(rule(evidence[r]), sources[r]) for r in ids}
    per = {name: e.accuracy(c, files, ids)[3] for name, c in credits.items()}
    return {"per_fact": {"detector": per.pop("detector"), "baselines": per}}


def test_without_a_signal_the_detector_does_not_beat_the_baselines():
    results = [per_fact(40 + k) for k in range(12)]
    mean = lambda values: np.mean(list(values.values()))
    gap = [mean(r["per_fact"]["detector"]) - mean(r["per_fact"]["baselines"]["random_carrier"]) for r in results]
    assert abs(np.mean(gap)) < 0.04                          # over 300 other draws: mean 0.000, sd 0.055
    assert sum(analyse.q3_test(r)["p"] < 0.05 for r in results) <= 2                # 3% of the 300 draws
    assert np.mean([mean(r["per_fact"]["baselines"]["random_carrier"]) for r in results]) == pytest.approx(0.39, abs=0.03)


def test_the_marked_sentences_alone_say_nothing_about_the_source():
    """No agent, the source included, is more likely to carry than another: marks are then no hint at all."""
    rates = []
    for seed in range(8):
        made = [make_evidence(r, FACTS[r.start["fact_id"]], slot, "test") for r in make_runs(300 + seed, source_carries=False)
                for slot in ("target", "companion")]
        evidence, files = {r: ev for r, ev, _ in made}, {r: key for r, _, key in made}
        sources = {r: ev["agents"].index(files[r]["source"]) for r, ev in evidence.items()}
        marks = {r: np.array([[len(k), 0 in k, bool(k)] for k in ev["slot_sentences"].values()], float)
                 for r, ev in evidence.items()}
        rates.append(np.mean(list(e.cross_validate(marks, sources, e.folds(files, FACTS)).values())))
    assert np.mean(rates) == pytest.approx(0.2, abs=0.04)
