"""False-positive rate of each confirmatory test on null data, and power for a planted effect (DESIGN 9).

Run this file directly to print the rates: python tests/test_stats_sim.py
"""

from pathlib import Path

import numpy as np
import pytest

from outbreak import analyse, stats
from outbreak.world import TOPOLOGIES, load_facts, make_cell

FACTS = load_facts(Path(__file__).parent / "fixtures" / "facts.json")
SIMS = 2000
FAST = dict(max_exact=0, n_perm=999)


def design():
    """The 80 G1 runs: fact, type and (topology, seed position group)."""
    rows = [(fid, f["type"], (t, stats.position_group(t, make_cell(f, t, 0).seed_node)))
            for fid, f in FACTS.items() for t in TOPOLOGIES]
    return [r[0] for r in rows], [r[2] for r in rows], sorted(FACTS), [FACTS[f]["type"] for f in sorted(FACTS)]


def rate(pvalue, sims=SIMS, seed=1):
    rng = np.random.default_rng(seed)
    return float(np.mean([pvalue(rng) <= 0.05 for _ in range(sims)]))


def q1_p(planted_f, weighted=False, sims=SIMS):
    """Tests 1 and 2 on per-run values with topology, position and fact effects (between-fact SD 0.1)."""
    runs, groups, ids, types = design()
    effect = {g: e for g, e in zip(sorted(set(groups)), np.linspace(-0.2, 0.2, len(set(groups))))}
    names = sorted(set(types))
    # two extreme types, the others in the middle: Cohen's f = range / (sd x sqrt(10)), with the run noise in sd
    sd_fact, sd_run = 0.1, 0.1
    spread = planted_f * np.sqrt(10) * np.sqrt(sd_fact ** 2 + sd_run ** 2 / 4)
    shift = dict(zip(names, (spread / 2, -spread / 2, 0, 0, 0)))

    def p(rng):
        fact = {f: rng.normal(shift[t], sd_fact) for f, t in zip(ids, types)}
        values = [fact[f] + effect[g] + rng.normal(0, sd_run) for f, g in zip(runs, groups)]
        weights = rng.integers(0, 12, len(runs)) if weighted else np.ones(len(runs))
        per_fact = analyse.adjusted_by_fact(runs, values, weights, groups)
        return stats.omnibus_test([per_fact[f][0] for f in ids], types, n_perm=999, seed=int(rng.integers(1 << 31)))["p"]
    return rate(p, sims)


def paired_p(effect_sd):
    """Tests 3 and 5 to 7: two-sided sign flip on 20 per-fact differences."""
    return rate(lambda rng: stats.sign_flip(rng.normal(effect_sd * 0.2, 0.2, 20),
                                            seed=int(rng.integers(1 << 31)), **FAST)["p"])


def q3_p(gain):
    """Test 4: the largest one-sided p against four baselines scored on the same facts."""
    def p(rng):
        shared = rng.normal(0, 0.1, 20)
        detector = 0.35 + gain + shared + rng.normal(0, 0.15, 20)
        return max(stats.sign_flip(detector - (0.35 + shared + rng.normal(0, 0.15, 20)), "greater",
                                   seed=int(rng.integers(1 << 31)), **FAST)["p"] for _ in range(4))
    return rate(p, 1000)


def holm_family():
    """Share of null grids with any of 7 independent tests significant after Holm."""
    def p(rng):
        raw = {t: stats.sign_flip(rng.normal(0, 0.2, 20), seed=int(rng.integers(1 << 31)), **FAST)["p"]
               for t in stats.TESTS}
        return min(stats.holm(raw).values())
    return rate(p, 1000)


def test_false_positive_rate_paired():
    assert 0.035 <= paired_p(0) <= 0.065


def test_power_paired_at_the_detectable_effect():
    assert 0.75 <= paired_p(stats.mde_paired(20)) <= 0.85


def test_false_positive_rate_q1_spread():
    assert 0.035 <= q1_p(0) <= 0.065


def test_false_positive_rate_q1_mutation():
    assert 0.03 <= q1_p(0, weighted=True, sims=1000) <= 0.07


def test_power_q1():
    assert q1_p(stats.mde_omnibus(5, 20), sims=1000) >= 0.70
    assert q1_p(2 * stats.mde_omnibus(5, 20), sims=300) >= 0.98


def test_q3_is_conservative_and_has_power():
    assert q3_p(0) <= 0.055
    assert q3_p(0.20) >= 0.80


def test_holm_family_error():
    assert 0.025 <= holm_family() <= 0.065


if __name__ == "__main__":
    f = stats.mde_omnibus(5, 20)
    print("paired null", paired_p(0), "power at mde", paired_p(stats.mde_paired(20)))
    print("q1 spread null", q1_p(0), "q1 mutation null", q1_p(0, weighted=True, sims=1000),
          "q1 power at f", q1_p(f, sims=1000), "at 2f", q1_p(2 * f, sims=300))
    print("q3 null", q3_p(0), "power +0.2", q3_p(0.2), "holm family null", holm_family())
