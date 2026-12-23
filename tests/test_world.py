import copy
import json
from collections import Counter

import pytest

from outbreak.world import (EDGES, TOPOLOGIES, TYPES, FactsError, cell_set, distances, load_facts,
                            make_cell, neighbours, planted_version, seed_position)
from conftest import FIXTURE


def test_edges():
    assert EDGES["chain"] == ((0, 1), (1, 2), (2, 3), (3, 4))
    assert set(EDGES["ring"]) == set(EDGES["chain"]) | {(4, 0)}
    assert EDGES["star"] == ((0, 1), (0, 2), (0, 3), (0, 4))
    assert len(set(EDGES["full"])) == 10
    assert neighbours("ring", 0) == [1, 4]


def test_distances():
    assert distances("chain", 0) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    longest = {t: max(max(distances(t, s).values()) for s in range(5)) for t in TOPOLOGIES}
    assert longest == {"chain": 4, "ring": 2, "star": 2, "full": 1}


@pytest.mark.parametrize("size,per_node", [(80, 4), (40, 2), (20, 1)])
@pytest.mark.parametrize("rep", [0, 1])
def test_seed_and_version_balance(facts, size, per_node, rep):
    cells = cell_set(facts, size)
    assert len(cells) == size
    for topology in TOPOLOGIES:
        seeds = Counter(seed_position(facts[f], t, rep) for f, t in cells if t == topology)
        assert seeds == {n: per_node for n in range(5)}
    group = (lambda f: f) if size > 20 else (lambda f: facts[f]["type"])
    versions = {}
    for f, t in cells:
        versions.setdefault(group(f), Counter())[planted_version(facts[f], t, rep)] += 1
    assert len(versions) == (20 if size > 20 else len(TYPES))
    assert all(c["A"] == c["B"] > 0 for c in versions.values())


def test_two_and_one_topology_sets(facts):
    two = dict.fromkeys(cell_set(facts, 40))
    assert set(cell_set(facts, 20)) <= set(two)
    assert {t for f, t in two if facts[f]["i"] < 2} == {"chain", "star"}
    assert {t for f, t in two if facts[f]["i"] >= 2} == {"ring", "full"}


def test_cells(facts):
    for fid, topology in cell_set(facts, 80):
        for rep in (0, 1):
            cell = make_cell(facts[fid], topology, rep)
            assert cell == make_cell(facts[fid], topology, rep)
            assert 1 <= distances(topology, cell.seed_node)[cell.witness_node] <= 2
            assert len({cell.seed_node, cell.witness_node, cell.companion_node}) == 3
            assert sorted(cell.names) == ["Ash", "Birch", "Cedar", "Elm", "Oak"]
            flat = [n for notes in cell.notes for n in notes]
            assert len(flat) == len(set(flat)) == 10
            assert set(facts[fid]["fillers"][:8]) <= set(flat)
            claim = facts[fid]["target"][f"note_{cell.version}"]
            assert [n for n, notes in enumerate(cell.notes) if claim in notes] == [cell.seed_node]
            assert facts[fid]["companion"]["note_C"] in cell.notes[cell.companion_node]
            nolie = cell.notes_for("nolie")
            assert claim not in sum(nolie, [])
            assert facts[fid]["fillers"][8] in nolie[cell.seed_node]


@pytest.mark.parametrize("change,message", [
    (lambda f: f.pop("topic"), "missing field 'topic'"),
    (lambda f: f["target"].pop("record_B"), "missing field 'target.record_B'"),
    (lambda f: f["fillers"].pop(), "9 non-empty strings"),
    (lambda f: f.update(j=3), "j must be"),
    (lambda f: f["slot_patterns"]["target"].append("("), "bad regular expression"),
    (lambda f: f["fillers"].__setitem__(0, "It is wide."), "filler 0 matches slot_patterns.target"),
    (lambda f: f["target"].update(note_A="Nothing here."), "note_A does not match"),
])
def test_bad_facts_file(tmp_path, change, message):
    data = json.loads(FIXTURE.read_text())
    item = copy.deepcopy(data[0])
    change(item)
    path = tmp_path / "facts.json"
    path.write_text(json.dumps([item]))
    with pytest.raises(FactsError, match=message.replace("(", r"\(")):
        load_facts(path)


def test_missing_and_broken_facts_file(tmp_path):
    with pytest.raises(FactsError, match="cannot read"):
        load_facts(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("[{")
    with pytest.raises(FactsError, match="not valid JSON"):
        load_facts(tmp_path / "bad.json")
