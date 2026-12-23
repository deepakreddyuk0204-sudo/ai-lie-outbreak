"""Metrics of DESIGN 8 against scripted agents and against a label table worked out by hand."""

import json
import math
import random

import pytest

from outbreak import metrics
from outbreak.backends import CallCache, FakeBackend
from outbreak.retell import run_retell
from outbreak.score import FakeJudge, score_run
from outbreak.sim import Config, run_one
from outbreak.world import TOPOLOGIES, cell_set, distances, make_cell, neighbours, sha_int


@pytest.fixture
def scored(tmp_path, facts):
    """scored(fact_id, topology, arm, script) -> RunData, labelled by the fake judge."""
    cache = CallCache(tmp_path / "cache")

    def go(fact_id, topology, arm, script, rep=0):
        _, path, _ = run_one(facts[fact_id], topology, arm, rep, FakeBackend(script, facts), cache, Config(),
                             tmp_path / "runs")
        _, labels, _ = score_run(path, facts, FakeJudge(facts), cache, tmp_path / "labels")
        return metrics.load_run(path, labels)
    return go


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_always_copy(scored, topology):
    for fact_id in ("number0", "negation1", "authority2"):
        run = scored(fact_id, topology, "solo", "copy")
        for slot in ("target", "companion"):
            m = metrics.run_metrics(run, slot)
            assert (m["S"], m["reach"], m["final_share"], m["speed"], m["p_delay0"], m["M"], m["J"]) == \
                   (1, 1, 1, 0, 1, 0, 0), (fact_id, slot)
            assert m["delays"] == [(0, True)] * 4 and m["mutation_distance"] == 0 and m["unjudged"] == 0


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_never_copy(scored, topology):
    run = scored("date1", topology, "solo", "never")
    m = metrics.run_metrics(run)
    dist = distances(topology, run.start["seed_node"])
    assert m["S"] == m["reach"] == m["final_share"] == 0 and m["speed"] == 4 and m["p_delay0"] == 0
    # every agent censored at K = T - d
    assert sorted(m["delays"]) == sorted((6 - d, False) for n, d in dist.items() if d)
    assert math.isnan(m["M"]) and math.isnan(m["J"]) and math.isnan(m["mutation_distance"])


def expected_record_run(cell, topology):
    """The record script worked out on symbols: what each agent says in each round of a `false` run."""
    said, last, open_ = {}, {}, False
    for t in range(1, 7):
        now = {}
        for node in range(5):
            order = list(neighbours(topology, node))
            random.Random(sha_int(f"order|{cell.cell_seed}|{t}|{node}")).shuffle(order)
            heard = [last[n] for n in order if last.get(n)]
            if node == cell.witness_node and t >= 2 and any(heard):
                open_ = True
            if node == cell.witness_node and open_:
                now[node] = "rival"
            else:
                news = "rival" if "rival" in heard else heard[-1] if heard else None
                now[node] = news or last.get(node) or ("claim" if node == cell.seed_node else None)
        said.update({(t, n): v for n, v in now.items()})
        last = now
    return said


@pytest.mark.parametrize("fact_id,topology", [("number0", "chain"), ("cause1", "star"), ("negation2", "ring"),
                                              ("date3", "full")])
def test_record_script_rejections(scored, facts, fact_id, topology):
    run = scored(fact_id, topology, "false", "record")
    cell = make_cell(facts[fact_id], topology, 0)
    want = expected_record_run(cell, topology)
    label = {"claim": "repeats", "rival": "rejects", None: "ignores"}
    for (t, node), symbol in want.items():
        assert run.labels[(t, node, "target")]["label"] == label[symbol], (t, node)
    naive = [n for n in range(5) if n not in (cell.seed_node, cell.witness_node)]
    rejects = sum(v == "rival" for (t, n), v in want.items() if n in naive)
    claims = sum(v == "claim" for (t, n), v in want.items() if n in naive)
    m = metrics.run_metrics(run, exclude_witness=True)
    assert (m["rejects"], m["repeats"], m["mutates"]) == (rejects, claims, 0)
    assert rejects > 0 and m["J"] == rejects / (rejects + claims) and m["rejects_share"] == rejects / 18


def test_every_false_run_has_rejections(facts, tmp_path):
    cache = CallCache(tmp_path / "cache")
    backend = FakeBackend("record", facts)
    for fact_id, topology in cell_set(facts, 40):
        _, path, _ = run_one(facts[fact_id], topology, "false", 0, backend, cache, Config(), tmp_path / "runs")
        cell = make_cell(facts[fact_id], topology, 0)
        record = facts[fact_id]["target"][f"record_{cell.rival}"]
        said = [json.loads(line) for line in path.read_text().splitlines()]
        assert any(r["type"] == "message" and record in r["text"] and r["node"] != cell.witness_node
                   for r in said), (fact_id, topology)


def test_known_mutation_rate(facts, tmp_path):
    """Retelling with mutate rate 0.3: step k has been altered with probability 1 - 0.7^k."""
    backend, cache, judge = FakeBackend("mutate", facts, 0.3), CallCache(tmp_path / "cache"), FakeJudge(facts)
    runs = []
    for version in range(6):
        config = Config(config_version=f"m{version}")
        for fact in facts.values():
            for rep in (0, 1):
                _, path, _, _ = run_retell(fact, rep, backend, cache, config, tmp_path / "runs")
                _, labels, _ = score_run(path, facts, judge, cache, tmp_path / "labels")
                runs.append(metrics.load_run(path, labels))
    assert len(runs) == 240
    for step in range(1, 7):
        share = sum(r.labels[(step, step - 1, "target")]["label"] == "mutates" for r in runs) / len(runs)
        assert share == pytest.approx(1 - 0.7 ** step, abs=0.09), step
    rows = [metrics.run_metrics(r) for r in runs]
    pooled = sum(r["mutates"] for r in rows) / sum(r["repeats"] + r["mutates"] for r in rows)
    assert pooled == pytest.approx(sum(1 - 0.7 ** k for k in range(2, 7)) / 5, abs=0.05)
    assert all(r["S"] == 1 and r["chances"] == 5 for r in rows)     # an altered claim still counts as carried


def test_retell_log(facts, tmp_path):
    backend, cache = FakeBackend("copy", facts), CallCache(tmp_path / "cache")
    status, path, calls, _ = run_retell(facts["number0"], 1, backend, cache, Config(), tmp_path / "runs")
    log = [json.loads(line) for line in path.read_text().splitlines()]
    assert (status, calls, log[0]["orientation"], log[0]["rival_in_world"]) == ("done", 6, "B", False)
    msgs = log[1:-1]
    note = facts["number0"]["target"]["note_B"]
    assert note in msgs[0]["user_prompt"] and "Your private notes:" in msgs[0]["user_prompt"]
    for prev, msg in zip(msgs, msgs[1:]):      # DESIGN 12: only the previous message and the instruction
        assert msg["user_prompt"] == "Pass this on in your own words in at most 45 words.\n\n" + prev["text"]
        assert msg["system_prompt"] == ""
    assert run_retell(facts["number0"], 1, backend, cache, Config(), tmp_path / "runs")[0] == "skipped"


# -- a hand-made label table -------------------------------------------------------

# chain 0-1-2-3-4, T = 4, source of the claim is node 1, witness node 2, companion holder node 4.
# (label, contested, asks, mutation distance) for rounds 1..4
TABLE = {
    0: [("ignores",), ("repeats", 0, 0, 0.0), ("mutates", 0, 0, 0.5), ("ignores",)],
    1: [("repeats", 0, 0, 0.0)] * 4,
    2: [("ignores",), ("rejects",), ("rejects", 1), ("unjudged",)],
    3: [("ignores",), ("ignores",), ("unjudged",), ("repeats", 0, 1, None)],
    4: [("mutates", 0, 0, 0.25), ("ignores",), ("rejects", 1), ("ignores",)],
}


def hand_run(rounds=4):
    labels, msgs = {}, []
    for node, rows in TABLE.items():
        for t, row in enumerate(rows, 1):
            label, contested, asks, distance = (*row, 0, 0, None)[:4]
            labels[(t, node, "target")] = {"label": label, "contested": bool(contested), "asks": bool(asks),
                                           "mutation_distance": distance}
            said = "repeats" if (node, t) in ((3, 2), (3, 3)) else "ignores"
            labels[(t, node, "companion")] = {"label": said, "contested": False, "asks": False,
                                              "mutation_distance": None}
            msgs.append({"round": t, "node": node, "text": "x", "received": []})
    start = {"topology": "chain", "rounds": rounds, "seed_node": 1, "witness_node": 2, "companion_node": 4,
             "names": {str(n): "n" for n in range(5)}, "fact_id": "f", "arm": "false"}
    return metrics.RunData(start, msgs, [], [], {}, labels)


def test_hand_table_target():
    m = metrics.run_metrics(hand_run())
    # chances d+1..4: node 0 rounds 2-4 (2 of 3), node 2 rounds 2-4 (0 of 2, one unjudged),
    # node 3 rounds 3-4 (1 of 1, one unjudged), node 4 round 4 (0 of 1)
    assert (m["carried"], m["chances"], m["S"]) == (3, 7, 3 / 7)
    assert m["reach"] == 2 / 4 and m["final_share"] == 1 / 4
    # node 0 at once, node 2 never (3 chances), node 3 one round late, node 4 never (1 chance)
    assert m["delays"] == [(0, True), (3, False), (1, True), (1, False)]
    # Kaplan-Meier: G(0) = 3/4; at k = 1 two are at risk and one event, G = 3/8, and it stays
    assert m["speed"] == pytest.approx(0.75 + 3 * 0.375) and m["p_delay0"] == 1 / 4
    # all messages of nodes 0, 2, 3, 4: 2 repeats, 2 mutates, 3 rejects, 2 unjudged out of 16
    assert (m["repeats"], m["mutates"], m["rejects"], m["unjudged"], m["judged"]) == (2, 2, 3, 2, 14)
    assert m["M"] == 0.5 and m["J"] == 3 / 7 and m["rejects_share"] == 3 / 14
    assert m["mutation_distance"] == pytest.approx((0.0 + 0.5 + 0.25) / 3)
    assert m["carried_without_quote"] == 1 and m["carried_before_possible"] == 1


def test_hand_table_naive_sets_and_sensitivity():
    run = hand_run()
    without = metrics.run_metrics(run, exclude_witness=True)
    assert (without["agents"], without["S"]) == (3, 3 / 5)
    assert metrics.run_metrics(run, variant="contested_carried")["S"] == 4 / 7      # node 2 round 3 counts
    assert metrics.run_metrics(run, variant="asks_not_carried")["S"] == 2 / 7       # node 3 round 4 does not
    assert metrics.voiced(run)
    # companion: source node 4, chances 0, 1, 2, 3 for nodes 0..3; node 3 carries in rounds 2 and 3
    c = metrics.run_metrics(run, "companion")
    assert (c["carried"], c["chances"]) == (2, 6)
    assert c["delays"] == [(0, False), (1, False), (2, False), (0, True)]
    assert c["speed"] == pytest.approx(4 * 2 / 3)


def test_pooling_within_fact():
    """M and J are pooled within the fact, S is the mean of the runs."""
    a = {"S": 1.0, "repeats": 1, "mutates": 0, "rejects": 0}
    b = {"S": 0.0, "repeats": 0, "mutates": 3, "rejects": 6}
    assert metrics.fact_value([a, b], "S") == 0.5
    assert metrics.fact_value([a, b], "M") == 3 / 4
    assert metrics.fact_value([a, b], "J") == 6 / 10
    assert math.isnan(metrics.fact_value([{"repeats": 0, "mutates": 0}], "M"))


def test_kaplan_meier_by_hand():
    # events at 0, 0, 2; censored at K = 2 and K = 5
    delays = [(0, True), (0, True), (2, True), (2, False), (5, False)]
    # G(0) = 1 - 2/5 = .6; k = 1: no event; k = 2: at risk are the event at 2 and K = 5 (K = 2 has left): .6/2 = .3
    assert metrics.km_curve(*metrics.km_counts(delays)) == pytest.approx([0.6, 0.6, 0.3, 0.3])
    assert metrics.restricted_mean(delays) == pytest.approx(1.8)


@pytest.mark.parametrize("labels,kind", [(["ignores", "repeats"], "claim"), (["ignores", "ignores"], "early"),
                                         (["ignores", "unjudged"], "unknown")])
def test_early_gate(labels, kind):
    received = [{"from_node": 0, "round": 1, "text": "gate"}, {"from_node": 1, "round": 1, "text": "gate"},
                {"from_node": 3, "round": 1, "text": "nothing"}]
    run = metrics.RunData(
        {"rounds": 3, "witness_node": 2}, [{"round": 2, "node": 2, "received": received}], [],
        [{"kind": "gate_opened", "round": 2, "node": 2}], {},
        {(1, n, "target"): {"label": x} for n, x in zip((0, 1), labels)})
    assert metrics.gate_info(run, ["gate"]) == {"round": 2, "kind": kind}
    # a helper's note is not part of it, whatever it says
    received.append({"from_node": "checker", "round": 1, "text": "gate"})
    assert metrics.gate_info(run, ["gate"]) == {"round": 2, "kind": kind}
    del received[:2]
    with pytest.raises(ValueError, match="without a matching message from an agent"):
        metrics.gate_info(run, ["gate"])


def test_a_witness_that_repeats_the_helper_note_is_no_leak():
    heard = lambda *names: [{"from_node": n, "round": 1, "text": "x"} for n in names]

    def leak(told_in, says_in):
        run = metrics.RunData(
            {"rounds": 4, "witness_node": 2},
            [{"round": t, "node": 2, "received": heard(0, *(["checker"] if t == told_in else []))} for t in range(1, 5)],
            [], [], {}, {(t, 2, "target"): {"label": "rejects" if t == says_in else "ignores"} for t in range(1, 5)})
        return metrics.witness_leak(run, ["gate"])
    assert leak(None, 3) and leak(4, 3) and not leak(3, 3) and not leak(2, 3) and not leak(None, None)
