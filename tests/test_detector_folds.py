"""The 20 held-out fact-and-network folds and the schedule behind the 20% baseline (DESIGN 10.5, 5.3)."""

from collections import Counter

import numpy as np
import pytest

from outbreak import detector as d
from outbreak import detector_eval as e
from outbreak.evidence import build
from outbreak.world import TOPOLOGIES, cell_set, make_cell, neighbours, seed_position
from synthetic import FACTS, fixed_salt, make_runs


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    evidence, key = build(FACTS, make_runs(11, signal=True, real_holder=True),
                          fixed_salt(tmp_path_factory.mktemp("folds")))
    files = key["files"]
    sources = {r: evidence[r]["agents"].index(f["source"]) for r, f in files.items()}
    return evidence, files, sources, e.folds(files, FACTS)


def test_fact_folds():
    groups = {}
    for fid, f in FACTS.items():
        groups.setdefault(e.fold(f), []).append(f["type"])
    assert sorted(groups) == [0, 1, 2, 3, 4] and all(len(g) == len(set(g)) == 4 for g in groups.values())


def test_no_fact_and_no_network_on_both_sides(world):
    _, files, _, splits = world
    assert len(splits) == 20
    for train, test in splits:
        for field in ("fact_id", "topology", "run_id"):
            assert not {files[r][field] for r in train} & {files[r][field] for r in test}, field
        assert {files[r]["slot"] for r in test} == {"target"} and len({files[r]["topology"] for r in test}) == 1
        assert Counter(files[r]["slot"] for r in train) == {"target": 72, "companion": 72}      # DESIGN 10.5
        assert len({files[r]["fact_id"] for r in train}) == 16 and len({files[r]["fact_id"] for r in test}) == 4
    tested = [r for _, test in splits for r in test]
    assert len(tested) == len(set(tested)) == 120
    assert Counter(files[r]["arm"] for r in tested) == {"solo": 80, "false": 40}


def test_the_truth_of_a_test_run_never_reaches_its_prediction(world, monkeypatch):
    evidence, files, sources, splits = world
    tables = {r: d.features(ev) for r, ev in evidence.items()}
    seen = []
    real = d.score
    monkeypatch.setattr(d, "score", lambda m, t: seen.append(real(m, t)) or seen[-1])
    for train, test in splits[:6]:
        # everything outside the training set gets another truth and other evidence: the model may not notice
        seen.clear()
        e.cross_validate(tables, sources, [(train, test)])
        first = [s.copy() for s in seen]
        lied = {r: s if r in set(train) else (s + 1) % 5 for r, s in sources.items()}
        other = {r: t if r in set(train) | set(test) else t * 100 for r, t in tables.items()}
        seen.clear()
        e.cross_validate(other, lied, [(train, test)])
        assert all((a == b).all() for a, b in zip(first, seen)) and len(seen) == len(test)


def test_any_guess_by_position_scores_a_fifth():
    """On the real schedule, for each network alone: each node, each number of neighbours, hub or ends."""
    for size, each in ((80, 4), (40, 2)):
        seeds = Counter((t, seed_position(FACTS[f], t, 0)) for f, t in cell_set(FACTS, size))
        assert len(seeds) == 20 and set(seeds.values()) == {each}
        for topology in TOPOLOGIES:
            cells = [make_cell(FACTS[f], t, 0) for f, t in cell_set(FACTS, size) if t == topology]
            degree = [len(neighbours(topology, n)) for n in range(5)]
            rules = [[n == k for n in range(5)] for k in range(5)] + [degree, [-x for x in degree]]
            for rule in rules:
                assert np.mean([e.credit(rule, c.seed_node) for c in cells]) == pytest.approx(0.2)


def test_leak_tests(world):
    evidence, files, sources, splits = world
    tables = {r: d.features(ev) for r, ev in evidence.items()}
    main = [r for _, test in splits for r in test if files[r]["arm"] == "solo"]
    crowded = [r for r in main if sum(evidence[r]["carries"].values()) >= 2]
    got = e.leak_tests(evidence, files, tables, sources, splits, main, crowded, n_shuffles=40)
    assert got["most_connected"] == pytest.approx(0.2) and set(got["fixed_node"].values()) == {0.2}
    assert got["position_features"] == pytest.approx(0.209375)        # the schedule alone fixes this number
    assert abs(got["label_only_renamed"]["mean"] - 0.2) < 0.04        # one renaming alone can be off by 0.1 and more
    assert 0.17 < got["shuffled_truth"]["mean"] < 0.23                # 40 draws: sd 0.007
    # with a real signal, training on random truth but scoring on the real one is no leak test at all
    odd = got["not_expected_to_be_0.2"]["trained_on_shuffled_scored_on_real"]
    assert odd["low_2.5"] < 0.12 and odd["high_97.5"] > 0.4
    real = np.mean([c for r, c in e.cross_validate(tables, sources, splits).items() if r in set(main)])
    assert real > got["shuffled_truth"]["high_97.5"] + 0.2
    assert got["detector_after_renaming"] == [pytest.approx(real)] * 5


def test_a_planted_leak_is_caught(world):
    """If a table held the truth, the shuffled-truth test would show it: it is not blind."""
    evidence, _, _, splits = world
    fake = {r: int(k) for r, k in zip(evidence, np.random.default_rng(3).integers(0, 5, len(evidence)))}
    tables = {r: np.column_stack([d.features(ev), np.arange(5) == fake[r]]) for r, ev in evidence.items()}
    assert np.mean(list(e.cross_validate(tables, fake, splits).values())) > 0.95


def test_new_agent_names_change_no_score():
    """The detector never sees a name, so other random names must give the very same credits."""
    rng = np.random.default_rng(5)
    tables = {r: rng.normal(size=(5, 9)) for r in "abcdefgh"}
    sources = {r: int(rng.integers(5)) for r in tables}
    splits = [(list("abcdef"), ["g", "h"])]
    again, moved = e.renaming(tables, sources, rng)
    assert any((again[r] != tables[r]).any() for r in tables)
    assert all((again[r][moved[r]] == tables[r][sources[r]]).all() for r in tables)
    assert e.cross_validate(again, moved, splits) == e.cross_validate(tables, sources, splits)
