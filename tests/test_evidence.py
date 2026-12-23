"""The evidence shows the detector only what DESIGN 10.1 allows (10.2 and 15)."""

import inspect
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from outbreak.backends import CallCache, FakeBackend, Reply
from outbreak.evidence import (FIELDS, LABELS, EvidenceError, build, check_evidence, fingerprint, make_evidence,
                               read_evidence, restore, slot_positions)
from outbreak.metrics import load_run
from outbreak.score import FakeJudge, score_run, versions
from outbreak.sim import Config, run_one
from synthetic import FACTS, make_runs

FORBIDDEN = ("round", "rounds", "arm", "seed", "source", "planted", "orientation", "note", "notes", "record", "witness",
             "companion", "cell", "node", "nodes", "raw_text", "trimmed", "duration_ms", "started_at", "run_id", "names",
             "patterns", "label", "labels", "claim_text", "call_seed", "cached", "slot", "topology", "fact_id", "type")


def walk(x, path=()):
    """Every (path, leaf) of a JSON value."""
    if isinstance(x, (dict, list)):
        for k, v in x.items() if isinstance(x, dict) else enumerate(x):
            yield from walk(v, (*path, k))
    else:
        yield path, x


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """Runs of the real simulator, every arm the detector uses, whose agents name each other."""
    tmp = tmp_path_factory.mktemp("sim")
    cache, judge = CallCache(tmp / "cache"), FakeJudge(FACTS)

    class Gossip(FakeBackend):
        def generate(self, messages, options):
            text = super().generate(messages, options).text
            heard = re.findall(r"^From (\w+): ", messages[-1]["content"], re.MULTILINE)
            return Reply(" ".join([text, *(f"{n} told me so, and {n.upper()}'s note agrees." for n in heard)]))

    out = []
    for fid in ("number0", "date1", "cause2", "authority3"):
        for topology in ("chain", "ring", "star", "full"):
            for arm in ("solo", "false"):
                _, path, _ = run_one(FACTS[fid], topology, arm, 0, Gossip("copy", FACTS), cache, Config(words=200),
                                     tmp / "runs")
                out.append(load_run(path, score_run(path, FACTS, judge, cache, tmp / "labels")[1]))
    return out


@pytest.fixture(scope="module")
def made(simulated):
    return [(r, *make_evidence(r, FACTS[r.start["fact_id"]], slot, "salt")) for r in simulated + make_runs(1)
            for slot in ("target", "companion")]


def test_only_the_allowed_fields(made):
    assert FIELDS == ("agents", "edges", "messages", "investigator_text", "carries", "slot_sentences")
    for _, _, ev, _ in made:
        check_evidence(json.loads(json.dumps(ev)))
        assert tuple(ev) == FIELDS
        keys = {k for path, _ in walk(ev) for k in path if isinstance(k, str)}
        assert keys == set(FIELDS) | set(LABELS)
        for path, leaf in walk(ev):              # beside the text: labels, yes/no and sentence positions, nothing else
            assert type(leaf) is {"carries": bool, "slot_sentences": int}.get(path[0], str)
            assert path[0] in ("messages", "investigator_text", "carries", "slot_sentences") or leaf in LABELS


def test_a_forbidden_field_is_refused(made):
    good = made[0][2]
    for key in FORBIDDEN:
        with pytest.raises(EvidenceError):
            check_evidence({**good, key: 1})
    a, b = good["edges"][0]
    for bad in ({**good, "carries": {k: int(v) for k, v in good["carries"].items()}},
                {**good, "messages": {**good["messages"], "P1": "Birch says so."}},
                {**good, "edges": good["edges"][::-1]}, {**good, "edges": [[b, a], *good["edges"][1:]]},
                {**good, "messages": dict(reversed(good["messages"].items()))},
                {**good, "agents": ["P2", "P1", "P3", "P4", "P5"]},
                *({**good, "slot_sentences": {**good["slot_sentences"], "P1": x}} for x in ([99], [-1], [0, 0], [True], "0")),
                {k: good[k] for k in FIELDS[:-1]}):
        with pytest.raises(EvidenceError):
            check_evidence(bad)


def test_text_search_for_what_must_not_be_there(made):
    arms = "solo|nolie|checker|source_rule|quarantine|placebo|baseline"
    for run, rid, ev, key in made:
        start, text = run.start, json.dumps(ev)
        for hidden in (start["run_id"], start["fact_id"], "_r0", "c0_", start["topology"] + "_", rid,
                       str(start.get("cell_seed", "no such number")), key["slot"] + '"'):
            assert hidden not in text, hidden
        prose = " ".join([*ev["messages"].values(), ev["investigator_text"]])
        assert not re.search(rf"\b({arms}|round \d|node|patient zero|ash|birch|cedar|elm|oak)\b", prose, re.IGNORECASE)
        assert not re.search(r"\b(true|false)\b", prose, re.IGNORECASE)
        # the messages are the delivered texts of the last round, and only those
        final = {m["node"]: m["text"] for m in run.messages if m["round"] == run.rounds}
        assert sorted(len(t.split()) for t in final.values()) == sorted(len(t.split()) for t in ev["messages"].values())


def test_no_raw_or_earlier_text(simulated):
    run = simulated[0]
    marked = [{**m, "raw_text": "RAW", "text": f"{m['text']} mark{m['round']}."} for m in run.messages]
    other = type(run)(run.start, marked, run.helpers, run.events, run.end, run.labels)
    text = json.dumps(make_evidence(other, FACTS[run.start["fact_id"]])[1])
    assert text.count("mark6.") == 5 and not re.search(r"mark[1-5]\.|RAW", text)


def test_repeats_and_mutates_look_the_same(simulated):
    run, fact = simulated[0], FACTS[simulated[0].start["fact_id"]]
    seen = set()
    for label in ("repeats", "mutates"):
        labels = {k: {**v, "label": label, "mutation_distance": 0.5, "claim_text": label} for k, v in run.labels.items()}
        seen.add(json.dumps(make_evidence(type(run)(run.start, run.messages, [], [], {}, labels), fact)[1]))
    assert len(seen) == 1 and '"P1": true' in seen.pop()
    unjudged = {k: {**v, "label": "unjudged"} for k, v in run.labels.items()}
    _, ev, key = make_evidence(type(run)(run.start, run.messages, [], [], {}, unjudged), fact)
    assert not any(ev["carries"].values()) and key["unjudged"] == 5


# -- the sentence positions -------------------------------------------------------------

def test_positions_come_from_the_text_and_the_patterns_alone(simulated):
    """Another arm, seed, planted version or set of labels leaves them exactly as they are."""
    assert list(inspect.signature(slot_positions).parameters) == ["text", "patterns"]
    for run in simulated + make_runs(7):
        fact = FACTS[run.start["fact_id"]]
        for slot in ("target", "companion"):
            first = make_evidence(run, fact, slot, "s")[1]
            start = {**run.start, "arm": "true", "seed_node": (run.start["seed_node"] + 1) % 5, "orientation": "?",
                     "witness_node": 0, "companion_node": 1, "planted_text": "?", "rival_text": "?", "rival_in_world": None}
            labels = {k: {**v, "label": "ignores" if v["label"] in ("repeats", "mutates") else "repeats"}
                      for k, v in run.labels.items()}
            other = make_evidence(type(run)(start, run.messages, [], [], {}, labels), fact, slot, "s")[1]
            assert other["slot_sentences"] == first["slot_sentences"]
            assert other["carries"] == {p: not c for p, c in first["carries"].items()}       # the same rule for both


def test_positions_do_not_show_which_version_is_planted():
    for fact in FACTS.values():
        target, companion = fact["target"], fact["companion"]
        for slot, texts in (("target", [target[k] for k in ("note_A", "note_B", "record_A", "record_B")]),
                            ("companion", [companion["note_C"], versions(fact, "companion")["D"]])):
            for text in texts:
                message = f"{fact['fillers'][0]} {text} {fact['fillers'][1]}"
                assert slot_positions(message, fact["slot_patterns"][slot]) == [1], (fact["fact_id"], text)
    # swap the two versions in whole messages, as if the other one had been planted
    for run in make_runs(8):
        fact = FACTS[run.start["fact_id"]]
        a, b = fact["target"]["note_A"], fact["target"]["note_B"]
        for m in run.messages:
            swapped = m["text"].replace(a[1:], "#").replace(b[1:], a[1:]).replace("#", b[1:])
            if a[0] == b[0]:
                assert slot_positions(swapped, fact["slot_patterns"]["target"]) == \
                    slot_positions(m["text"], fact["slot_patterns"]["target"])


def test_every_message_that_says_something_has_a_marked_sentence():
    """On the hand-written messages: what the judge may label is marked, and so is a mere mention."""
    gold = json.loads((Path(__file__).parent / "fixtures" / "gold_messages.json").read_text(encoding="utf-8"))
    mentioned = 0
    for g in gold:
        found = slot_positions(g["message"], FACTS[g["fact_id"]]["slot_patterns"][g["slot"]])
        assert found or g["label"] == "ignores", g
        mentioned += bool(found) and g["label"] == "ignores"
    assert mentioned >= 5


def test_renaming_is_complete_and_only_the_key_undoes_it(made):
    named = 0
    for run, _, ev, key in made:
        final = {m["node"]: m["text"] for m in run.messages if m["round"] == run.rounds}
        back = restore(ev, key)
        # names in capitals come back in normal case; everything else is letter for letter the same
        assert {n: t.casefold() for n, t in back.items()} == {n: t.casefold() for n, t in final.items()}
        assert sorted(key["nodes"].values()) == [0, 1, 2, 3, 4] and key["names"].keys() == key["nodes"].keys()
        named += sum(len(re.findall(r"\bP[1-5]\b", t)) for t in ev["messages"].values())
        real = {frozenset(e) for e in run.start["edges"]}
        assert {frozenset(key["nodes"][p] for p in e) for e in ev["edges"]} == real
        assert key["nodes"][key["source"]] == run.source(key["slot"])
        assert {key["nodes"][p]: c for p, c in ev["carries"].items()} == {
            n: run.labels[(run.rounds, n, key["slot"])]["label"] in ("repeats", "mutates") for n in range(5)}
    assert named > 500


def test_labels_say_nothing_about_nodes_or_roles():
    """Over 1000 salts, P1 is each node and the seed one time in five; the two files of a run are renamed apart."""
    run = make_runs(2)[0]
    fact = FACTS[run.start["fact_id"]]
    node, seed, linked, ids = Counter(), Counter(), 0, set()
    for salt in range(1000):
        (rid, _, a), (rid2, _, b) = (make_evidence(run, fact, slot, str(salt)) for slot in ("target", "companion"))
        node[a["nodes"]["P1"]] += 1
        seed[a["source"]] += 1
        linked += a["nodes"] == b["nodes"]
        ids |= {rid, rid2}
    assert all(150 <= node[n] <= 250 for n in range(5)) and all(150 <= seed[p] <= 250 for p in LABELS)   # sd 12.6
    assert linked < 25 and len(ids) == 2000                          # 1 in 120 by chance


def test_files_and_key(tmp_path):
    runs = make_runs(3)[:6]
    evidence, key = build(FACTS, runs, tmp_path)
    files = {p.stem for p in (tmp_path / "evidence").iterdir()}
    assert files == set(evidence) == set(key["files"]) and len(files) == 12
    assert not any(p.name.startswith("evidence_key") for p in (tmp_path / "evidence").iterdir())
    assert all(re.fullmatch("[0-9a-f]{16}", f) for f in files)
    before = {p.name: p.read_bytes() for p in (tmp_path / "evidence").iterdir()}
    build(FACTS, runs[::-1], tmp_path)                    # the salt in the key makes it repeatable
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "evidence").iterdir()}
    other = tmp_path / "other"
    build(FACTS, runs, other)                             # without that key nobody gets the same names again
    assert not files & {p.stem for p in (other / "evidence").iterdir()}
    rid = min(files)
    path = tmp_path / "evidence" / f"{rid}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "round": 6}))
    with pytest.raises(EvidenceError):
        read_evidence(tmp_path, rid)


def test_fingerprint_notices_a_changed_label():
    runs = make_runs(4)[:3]
    first = fingerprint(runs)
    assert first == fingerprint(runs[::-1])
    row = runs[0].labels[(6, 0, "target")]
    runs[0].labels[(6, 0, "target")] = {"label": "rejects" if row["label"] != "rejects" else "repeats"}
    assert fingerprint(runs) != first


def test_real_facts_never_hold_an_agent_name():
    for fact in FACTS.values():
        check_evidence(make_evidence(make_runs(5)[0], fact)[1])
        assert not re.search(r"\bP[1-5]\b", json.dumps(fact))
    assert len(LABELS) == 5
