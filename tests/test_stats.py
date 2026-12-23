"""Bootstrap, permutation tests, Holm and detectable effects, against hand or slow independent calculations."""

import itertools
import random

import numpy as np
import pytest
from scipy.stats import f_oneway

from outbreak import stats


@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_sign_flip_against_full_enumeration(alternative):
    d = [0.31, -0.05, 0.12, 0.20, -0.18, 0.09, 0.02]
    observed = sum(d) / len(d)
    hits = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        value = sum(s * x for s, x in zip(signs, d)) / len(d)
        hits += abs(value) >= abs(observed) - 1e-12 if alternative == "two-sided" else value >= observed - 1e-12
    exact = hits / 2 ** len(d)
    got = stats.sign_flip(d, alternative)
    assert got["exact"] and got["p"] == exact and got["statistic"] == pytest.approx(observed)
    sampled = stats.sign_flip(d, alternative, n_perm=40000, max_exact=0)
    assert not sampled["exact"] and sampled["p"] == pytest.approx(exact, abs=0.01)


def test_sign_flip_by_hand():
    assert stats.sign_flip([1, 1, 1, 1, 1])["p"] == 2 / 32
    assert stats.sign_flip([1, 1, 1, 1, 1], "greater")["p"] == 1 / 32
    assert stats.sign_flip([0, 0, 0])["p"] == 1
    assert stats.sign_flip([]) is None


def test_omnibus_against_full_enumeration():
    values = [0.9, 0.7, 0.55, 0.6, 0.2, 0.45, 0.5]
    types = ["a", "a", "b", "b", "c", "c", "c"]

    def f(labels):
        return f_oneway(*[[v for v, t in zip(values, labels) if t == g] for g in "abc"]).statistic

    observed = f(types)
    every = [f(p) >= observed - 1e-9 for p in itertools.permutations(types)]
    got = stats.omnibus_test(values, types, n_perm=40000)
    assert got["statistic"] == pytest.approx(observed)
    assert got["p"] == pytest.approx(sum(every) / len(every), abs=0.01)
    assert got["n"] == 7 and got["n_types"] == 3


def test_omnibus_edge_cases():
    types = ["a", "a", "b", "b"]
    assert stats.omnibus_test([0.5] * 4, types)["p"] == 1          # F is 0/0, which is no evidence
    assert stats.omnibus_test([1, 1, 0, 0], types)["p"] == pytest.approx(2 / 6, abs=0.02)
    nan = float("nan")
    assert stats.omnibus_test([1, nan, 0, 0.5], types)["n"] == 3
    assert stats.omnibus_test([1, nan, 0, nan], types) is None


def test_holm_by_hand():
    got = stats.holm({"a": 0.01, "b": 0.002, "c": 0.03, "d": 0.5, "e": None})
    # family of 7: 7 x .002, 6 x .01, 5 x .03, 4 x .5 capped at 1
    assert got == {"a": pytest.approx(0.06), "b": pytest.approx(0.014), "c": pytest.approx(0.15), "d": 1.0,
                   "e": None}
    # a corrected value never falls below the one before it: 7 x .01 = .07, 6 x .011 = .066
    assert stats.holm({"x": 0.01, "y": 0.011}) == {"x": pytest.approx(0.07), "y": pytest.approx(0.07)}
    assert len(stats.TESTS) == 7


def test_bootstrap_against_a_loop():
    values = [0.1, 0.4, 0.35, 0.8, 0.55, 0.2, 0.9, 0.65, 0.3, 0.45]
    rng = random.Random(5)
    means = sorted(sum(rng.choices(values, k=10)) / 10 for _ in range(10000))
    value, ci, n = stats.bootstrap_mean(values + [float("nan")])
    assert value == pytest.approx(sum(values) / 10) and n == 10
    assert ci == pytest.approx([means[250], means[9750]], abs=0.012)


def test_pooled_delay_is_clustered_by_fact():
    # fact 1: four agents at delay 0; fact 2: four censored with 4 chances. Pooled: half never, so G = 0.5.
    events, at_risk = [[4, 0, 0, 0], [0, 0, 0, 0]], [[4, 0, 0, 0], [4, 4, 4, 4]]
    value, ci, n = stats.km_restricted_mean(events, at_risk)
    assert value == pytest.approx(2.0) and n == 2
    # resampling whole facts gives only all-fast, mixed or all-never
    assert ci == pytest.approx([0.0, 4.0])


def test_adjust_and_positions():
    out = stats.adjust([1, 2, 10, 20], ["a", "a", "b", "b"])
    assert list(out) == [-0.5, 0.5, -5, 5]
    weighted = stats.adjust([1, 2, np.nan], ["a", "a", "a"], [3, 1, 0])
    assert list(weighted[:2]) == [-0.25, 0.75] and np.isnan(weighted[2])
    assert [stats.position_group("chain", n) for n in range(5)] == \
        ["end", "next to end", "centre", "next to end", "end"]
    assert [stats.position_group("star", n) for n in (0, 3)] == ["hub", "leaf"]
    assert stats.position_group("ring", 2) == stats.position_group("full", 4) == "one"


def test_detectable_effects_match_design_9_3():
    assert stats.mde_paired(20) == pytest.approx(0.66, abs=0.005)
    assert stats.mde_paired(20, 0.05 / 7) == pytest.approx(0.87, abs=0.005)
    assert stats.mde_omnibus(5, 20) == pytest.approx(0.90, abs=0.005)
