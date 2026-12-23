"""Features, baselines, ties and the zero-shot call, on small hand-made evidence with known answers."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from outbreak import detector as d
from outbreak.backends import CallCache, CallFailed, FakeBackend, Reply
from outbreak.detector_eval import credit, main
from outbreak.evidence import LABELS, check_evidence, slot_positions

CHAIN = [["P1", "P2"], ["P2", "P3"], ["P3", "P4"], ["P4", "P5"]]
STAR = [["P1", "P2"], ["P1", "P3"], ["P1", "P4"], ["P1", "P5"]]
FULL = [[a, b] for i, a in enumerate(LABELS) for b in LABELS[i + 1:]]
CLAIM = "The gate is 34 metres wide."
TEA = "Tea is served at the cottage."


def evidence(carriers, edges=CHAIN, text=None, **messages):
    ev = {"agents": list(LABELS), "edges": edges,
          "messages": {p: messages.get(p) or ((text or f"{CLAIM} {TEA}") if p in carriers else "A bench stands by the water.")
                       for p in LABELS},
          "investigator_text": "statements about the size of the opening", "carries": {p: p in carriers for p in LABELS}}
    ev["slot_sentences"] = {p: slot_positions(t, ["gate", "metres"]) for p, t in ev["messages"].items()}
    check_evidence(ev)
    return ev


def row(ev, agent):
    return dict(zip(d.FEATURES, d.features(ev)[LABELS.index(agent)]))


def test_features_by_hand():
    ev = evidence(["P2", "P3", "P5"], CHAIN,
                  P2=CLAIM + " " + TEA,
                  P3="P2 told me the gate may be 34 metres wide.",
                  P4="P2 says the gate is 34 metres wide, but the record gives 46 metres. Anglers meet in September.",
                  P5="Anglers meet in September. The gate is 34 metres wide.")
    assert d.FEATURES == ("carries", "hedged", "attributes", "named_as_source", "slot_share", "slot_first",
                          "similarity_to_central", "neighbours_carry", "closeness_to_carriers")
    p2, p3, p4, p5, p1 = (row(ev, p) for p in ("P2", "P3", "P4", "P5", "P1"))
    assert [r["carries"] for r in (p1, p2, p3, p4, p5)] == [0, 1, 1, 0, 1]
    assert (p2["hedged"], p3["hedged"], p5["hedged"]) == (0, 1, 0)
    assert (p2["attributes"], p3["attributes"], p4["attributes"], p5["attributes"]) == (0, 1, 1, 0)
    assert p2["named_as_source"] == 2 and p3["named_as_source"] == p5["named_as_source"] == 0     # P3 and P4 name it
    assert p2["slot_share"] == pytest.approx(6 / 12) and p5["slot_share"] == pytest.approx(6 / 10)
    assert p3["slot_share"] == 1 and p1["slot_share"] == 0
    assert (p2["slot_first"], p3["slot_first"], p5["slot_first"], p1["slot_first"]) == (1, 1, 0, 0)
    assert p1["neighbours_carry"] == 1 and p2["neighbours_carry"] == 0.5 and p4["neighbours_carry"] == 1
    assert p2["closeness_to_carriers"] == pytest.approx((1 + 1 / 3) / 2)       # P3 one link away, P5 three
    assert p1["closeness_to_carriers"] == pytest.approx((1 + 1 / 2 + 1 / 4) / 3)
    assert max(ev["messages"], key=lambda p: row(ev, p)["similarity_to_central"]) in ("P2", "P5", "P3")


def test_distances():
    ev = evidence([], CHAIN)
    assert d.graph_distances(ev)["P1"] == {"P1": 0, "P2": 1, "P3": 2, "P4": 3, "P5": 4}
    assert d.graph_distances(evidence([], STAR))["P3"] == {"P3": 0, "P1": 1, "P2": 2, "P4": 2, "P5": 2}
    assert set(d.graph_distances(evidence([], FULL))["P3"].values()) == {0, 1}


def test_features_do_not_depend_on_the_labels():
    """Swap the names P1..P5 around: every agent keeps its numbers."""
    ev = evidence(["P2", "P3", "P5"], CHAIN, P3="P2 told me the gate is 34 metres wide.", P5=TEA + " " + CLAIM)
    new = dict(zip(LABELS, ("P4", "P1", "P5", "P2", "P3")))
    swap = lambda t: d.PERSON.sub(lambda m: new[m[0]], t)
    moved = {"agents": list(LABELS), "edges": sorted(sorted((new[a], new[b])) for a, b in ev["edges"]),
             "messages": {new[p]: swap(t) for p, t in ev["messages"].items()},
             "investigator_text": ev["investigator_text"], "carries": {new[p]: c for p, c in ev["carries"].items()},
             "slot_sentences": {new[p]: k for p, k in ev["slot_sentences"].items()}}
    moved = {k: ({p: v[p] for p in LABELS} if isinstance(v, dict) else v) for k, v in moved.items()}
    check_evidence(moved)
    a, b = d.features(ev), d.features(moved)
    for p in LABELS:
        assert a[LABELS.index(p)] == pytest.approx(b[LABELS.index(new[p])])


def test_only_the_marked_sentences_count():
    ev = evidence(["P1", "P2"], FULL, P1=f"{TEA} {CLAIM} P3 told me so. The gate may be old.", P4="The gate is worth a visit.")
    assert d.slot_text(ev) == {"P1": [CLAIM, "The gate may be old."], "P2": [CLAIM], "P3": [],
                               "P4": ["The gate is worth a visit."], "P5": []}
    p1, p4 = row(ev, "P1"), row(ev, "P4")
    assert (p1["hedged"], p1["attributes"], p1["slot_first"]) == (1, 0, 0)        # "P3 told me so" is not marked
    assert p1["slot_share"] == pytest.approx(11 / 21) and (p4["slot_share"], p4["slot_first"], p4["carries"]) == (1, 1, 0)
    assert d.BASELINES["most_confident"](ev)[:2].tolist() == [-0.5, 0]


# -- baselines, by the number of carriers --------------------------------------------------

def credits(ev, seed):
    return {name: credit(rule(ev), LABELS.index(seed)) for name, rule in {**d.BASELINES, **d.EXTRA_RULES}.items()}


def test_no_carriers_everybody_ties():
    ev = evidence([], STAR)
    assert not d.features(ev).any()
    got = credits(ev, "P1")
    assert got == {**dict.fromkeys(got, 0.2), "most_connected": 1.0}
    assert credits(ev, "P4") == {**dict.fromkeys(got, 0.2), "most_connected": 0.0}


def test_one_carrier():
    ev = evidence(["P4"], STAR)
    hit, miss = credits(ev, "P4"), credits(ev, "P2")
    assert hit == {**dict.fromkeys(hit, 1.0), "random_agent": 0.2, "most_connected": 0.0}
    assert miss == {**dict.fromkeys(miss, 0.0), "random_agent": 0.2, "most_connected": 0.0}


def test_all_carriers_with_the_same_text():
    for edges in (CHAIN, STAR, FULL):
        ev = evidence(LABELS, edges)
        got = {p: credits(ev, p) for p in LABELS}
        assert all(g["random_carrier"] == g["most_confident"] == g["random_agent"] == 0.2 for g in got.values())
        assert all(g["most_connected"] == g["most_connected_carrier"] for g in got.values())
        # whatever a rule does with ties, over all five possible seeds it earns exactly one point
        for name in got["P1"]:
            assert sum(g[name] for g in got.values()) == pytest.approx(1)


def test_most_confident_counts_words_about_the_slot_only():
    ev = evidence(["P1", "P2", "P3"], FULL, P1="The gate is definitely 34 metres wide, confirmed.",
                  P2="The gate may be 34 metres wide. " + TEA,
                  P3="The gate is 34 metres wide. Certainly, definitely, clearly the cottage serves tea.")
    scores = d.BASELINES["most_confident"](ev)
    assert scores[:3].tolist() == [2, -1, 0] and scores[3] == -np.inf
    # DESIGN 10.4: the two word lists
    design = (Path(__file__).parent.parent / "DESIGN.md").read_text(encoding="utf-8")
    lists = design.split("Word lists for \"most confident\" are fixed before results. ")[1].split("\n")[0]
    certain, hedge = lists.removeprefix("Certainty: ").rstrip(".").split(". Hedge: ")
    for words, pattern in ((certain, d.CERTAIN), (hedge, d.HEDGE)):
        assert set(pattern.pattern.split("(")[1].split(")")[0].split("|")) == set(words.split(", "))


def test_ties_split_the_credit():
    assert credit([1, 1, 0, 0, 0], 0) == credit([1, 1, 0, 0, 0], 1) == 0.5
    assert credit([1, 1, 0, 0, 0], 2) == 0 and credit([0] * 5, 3) == 0.2
    assert credit([0.3, 0.3 + 1e-12, 0, 0, 0], 0) == 0.5                 # rounding noise is a tie
    assert credit([-np.inf, 0, 0, -np.inf, -np.inf], 1) == 0.5


# -- the main detector ------------------------------------------------------------------------

def test_scores_add_to_one_and_equal_agents_tie():
    tables = [d.features(evidence([p], CHAIN)) for p in LABELS]
    model = d.fit(tables, list(range(5)))
    s = d.score(model, tables[2])
    assert s.sum() == pytest.approx(1) and s.argmax() == 2
    flat = d.score(model, d.features(evidence([], CHAIN)))
    assert flat == pytest.approx([0.2] * 5) and credit(flat, 4) == 0.2
    assert model[-1].alpha == 1 / d.C == 1.0


def test_standardisation_uses_the_training_runs_only():
    rng = np.random.default_rng(1)
    tables = [rng.random((5, 9)) for _ in range(30)]
    model = d.fit(tables, [0] * 30)
    assert model[0].mean_ == pytest.approx(np.vstack(tables).mean(axis=0))
    assert model[0].scale_ == pytest.approx(np.vstack(tables).std(axis=0))
    before = model[0].mean_.copy()
    d.score(model, rng.random((5, 9)) * 1000)
    assert (model[0].mean_ == before).all()


def test_the_predicting_code_cannot_reach_the_key():
    """detector.py opens nothing and imports nothing that holds the truth."""
    tree = ast.parse(Path(d.__file__).read_text(encoding="utf-8"))
    imported = {n.module if isinstance(n, ast.ImportFrom) else a.name for n in ast.walk(tree)
                if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert imported == {"re", "collections", "numpy", "sklearn.linear_model", "sklearn.pipeline",
                        "sklearn.preprocessing", None, "backends", "score", "world"}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"open", "read_text", "Path", "glob", "loads", "load"}


# -- the zero-shot detector ------------------------------------------------------------------

class Answer(FakeBackend):
    def __init__(self, reply):
        super().__init__("copy", {})
        self.reply, self.prompts, self.options, self.digest = reply, [], [], reply or "none"

    def generate(self, messages, options):
        self.prompts.append(messages)
        self.options.append(options)
        if self.reply is None:
            raise CallFailed("timed out")
        return Reply(self.reply)


@pytest.mark.parametrize("reply,agent", [("P3", 2), (" p3.\n", 2), ("**P5**", 4), ("P3 or P4", None), ("P6", None),
                                         ("Person 3", None), ("", None), ("I think P3", None), (None, None)])
def test_zero_shot_answer(reply, agent):
    scores, _, usable = d.zero_shot(evidence(["P3"]), Answer(reply))
    assert usable == (agent is not None)
    assert [credit(scores, k) for k in range(5)] == ([0.2] * 5 if agent is None else [float(k == agent) for k in range(5)])


def test_zero_shot_is_one_cached_call_with_the_evidence_only(tmp_path):
    ev, backend, cache = evidence(["P3", "P4"], STAR), Answer("P3"), CallCache(tmp_path)
    for _ in range(2):
        d.zero_shot(ev, backend, cache)
    (messages,), = [backend.prompts]
    text = messages[0]["content"]
    assert len(messages) == 1 and all(f"\n{p}: {t}\n" in text for p, t in ev["messages"].items())
    assert "P1 - P2, P1 - P3, P1 - P4, P1 - P5" in text and "carries the statement: P3, P4." in text
    assert ev["investigator_text"] in text and "nobody" in d.investigator_prompt(evidence([]))
    assert json.loads(json.dumps(d.OPTIONS))["temperature"] == 0
    assert backend.options[0]["format"]["enum"] == ev["agents"]        # the model can only name an agent
    # the carriers it is told are the `carries` feature of the main detector, and the prompt holds nothing beyond the file
    for named in ([], ["P2"], LABELS):
        ev = evidence(named)
        told = d.investigator_prompt(ev).split("carries the statement: ")[1].split(".\n")[0]
        assert told == (", ".join(named) or "nobody")
        assert d.features(ev)[:, 0].tolist() == [p in named for p in LABELS]


def test_no_fake_answers_next_to_real_runs(tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps({"models": {"main": "qwen3:8b", "second": "ministral-3:3b"}}))
    facts = Path(__file__).parent / "fixtures" / "facts.json"
    assert main(["--facts", str(facts), "--out", str(tmp_path), "--zero-shot", "fake"]) == 1
    assert "no fake zero-shot" in capsys.readouterr().err and not (tmp_path / "detector.json").exists()
