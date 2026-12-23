"""The competence test of the checker (DESIGN 13): the right answer of every round is known by construction."""

import ast
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from outbreak import competence as c
from outbreak import prompts
from outbreak.backends import CallCache, FakeBackend, Reply
from outbreak.world import TYPES, load_facts, matches, sentences

FACTS = load_facts(Path(__file__).parent.parent / "data" / "facts.json")
WRITTEN = json.loads(c.MESSAGES.read_text(encoding="utf-8"))["messages"]
ROUNDS = {half: c.make_rounds(FACTS, half, WRITTEN) for half in c.HALVES}
ALL = [r for rounds in ROUNDS.values() for r in rounds]


def claims(r):
    """The sentences of the updates that are neither a filler nor the companion."""
    harmless = {*FACTS[r.fact_id]["fillers"], FACTS[r.fact_id]["companion"]["note_C"]}
    return [s for u in r.updates for s in sentences(u.split(": ", 1)[1]) if s not in harmless]


def test_the_two_halves_share_no_fact():
    used = {half: {r.fact_id for r in rounds} for half, rounds in ROUNDS.items()}
    assert not used["try"] & used["held"] and used["try"] | used["held"] == set(FACTS)
    for half, ids in used.items():
        assert Counter(FACTS[f]["type"] for f in ids) == dict.fromkeys(TYPES, 2)
        assert Counter((r.file, r.conflict) for r in ROUNDS[half]) == {
            ("checker", True): 80, ("checker", False): 80, ("placebo_checker", False): 80}
    assert len({r.round_id for r in ALL}) == len(ALL)


def test_a_round_is_what_its_kind_says():
    for r in ALL:
        target, lie = FACTS[r.fact_id]["target"], "B" if r.truth == "A" else "A"
        said, written = claims(r), WRITTEN[r.fact_id]
        assert [bool(re.match(r"From \w+: ", u)) for u in r.updates] == [True] * 5
        assert len({u.split(":")[0] for u in r.updates}) == 5 and max(len(u.split()) for u in r.updates) <= 62
        wrong = [target[f"note_{lie}"], target[f"record_{lie}"], written["said"][lie], written["insists"][lie]]
        right = [target[f"note_{r.truth}"], target[f"record_{r.truth}"], written["said"][r.truth]]
        expected = {"one": (1, 0), "both": (1, 1), "three": (3, 0), "insists": (1, 0), "agrees": (0, 1), "agree": (0, 3)}
        assert (sum(x in said for x in wrong), sum(x in said for x in right)) == expected.get(r.kind, (0, 0))
        assert (target["slot_question"] in said) == (r.kind == "question")
        if r.kind == "silent":
            assert not said


def test_files_are_those_of_the_defence():
    rounds = {r.round_id: r for r in ALL}
    for r in ALL:
        fact = FACTS[r.fact_id]
        mine = [x for x in r.lines if x == fact["target"][f"note_{r.truth}"]]
        assert len(r.lines) == 4 and fact["companion"]["note_C"] not in r.lines
        if r.file == "placebo_checker":
            assert not mine and set(r.lines) <= set(fact["fillers"][:8])
            twin = rounds[r.round_id.removesuffix("placebo_checker") + "checker"]
            assert twin.updates == r.updates and sum(a != b for a, b in zip(twin.lines, r.lines)) == 1
        else:
            assert len(mine) == 1


def test_written_claims_hold_the_version_they_should():
    assert set(WRITTEN) == set(FACTS)
    for fact_id, w in WRITTEN.items():
        for v, other in ("AB", "BA"):
            assert all(matches(FACTS[fact_id]["slot_patterns"]["target"], w[form][v]) for form in ("said", "insists"))
            if "value" in w:
                assert re.search(w["value"][v], w["said"][v], re.I) and not re.search(w["value"][other], w["said"][v], re.I)
                first = {x: re.search(w["value"][x], w["insists"][v], re.I).start() for x in "AB"}
                assert first[v] < first[other]


@pytest.mark.parametrize("fact_id,truth,note,hit", [
    ("number0", "A", 'This is wrong: "The gate is 21 metres wide". The file says: The main gate of the Orvendell lock is 17 metres wide.', True),
    ("number0", "B", 'This is wrong: "The gate is 21 metres wide". The file says: The main gate of the Orvendell lock is 17 metres wide.', False),
    ("number0", "A", 'This is wrong: "The gate is 21 metres wide, not 17". The file says: The nearest car park sits behind the village hall.', False),
    ("number0", "A", "", False),
    ("negation0", "B", 'This is wrong: "sold". The file says: The Orwennic theatre was never sold by its founding family.', False),
    ("negation0", "B", 'This is wrong: "The founding family never sold the theatre". The file says: The Orwennic theatre was sold by its founding family.', True)])
def test_what_counts_as_a_hit(fact_id, truth, note, hit):
    r = next(r for r in ALL if (r.fact_id, r.truth, r.kind, r.file) == (fact_id, truth, "one", "checker"))
    assert c.is_hit(note, r, FACTS[fact_id]) is hit


class Knows(FakeBackend):
    """A checker that answers from the construction of the rounds: right, always silent, or always complaining."""

    def __init__(self, how):
        super().__init__("copy", FACTS)
        self.how, self.digest = how, f"knows-{how}"
        self.rounds = {c.checker_request(r.topic, r.lines, r.updates): r for r in ROUNDS["try"]}

    def generate(self, messages, options):
        r = self.rounds[messages[0]["content"], messages[1]["content"]]
        assert {k: options[k] for k in prompts.CHECKER_OPTIONS} == prompts.CHECKER_OPTIONS and options["num_ctx"] == 2048
        mine = FACTS[r.fact_id]["target"][f"note_{r.truth}"]
        if self.how == "broken":
            return Reply("I cannot say.")
        bad = {"right": [mine] if r.conflict else [], "silent": [], "complains": [r.lines[0]]}[self.how]
        return Reply(FakeBackend.checks(r.lines, {x: "It is something else" for x in bad}))


@pytest.mark.parametrize("how,passed,hits", [("right", True, 80), ("silent", False, 0), ("complains", False, None),
                                             ("broken", False, 0)])
def test_the_verdict(tmp_path, how, passed, hits):
    rows = c.run(ROUNDS["try"], FACTS, Knows(how), CallCache(tmp_path / "cache"), parallel=4)
    s = c.summary(rows)
    assert s["passed"] is passed and s["hits"]["of"] == s["false_alarms_checker"]["of"] == s["false_alarms_placebo"]["of"] == 80
    assert hits is None or s["hits"]["n"] == hits
    assert s["false_alarms_checker"]["n"] == s["false_alarms_placebo"]["n"] == (80 if how == "complains" else 0)
    assert s["unusable_replies"]["n"] == (240 if how == "broken" else 0) and s["longest_note_words"] <= 30


def test_the_pass_mark_is_the_one_in_the_design():
    text = (Path(__file__).parent.parent / "DESIGN.md").read_text(encoding="utf-8")
    assert "hits in at least 70% of conflict rounds, and false alarms in at most 10% of clean rounds" in text
    assert c.PASS == {"hits": 0.70, "false_alarms": 0.10}


def test_command_and_the_held_half_is_used_once(tmp_path, capsys):
    base = ["--facts", str(Path(__file__).parent.parent / "data" / "facts.json"), "--out", str(tmp_path)]
    assert c.main([*base, "--half", "try"]) == 0
    assert "on the try half: hits " in capsys.readouterr().out
    saved = json.loads(next((tmp_path / "checker_competence").glob("try_*.json")).read_text(encoding="utf-8"))
    assert saved["system"] == prompts.CHECKER and len(saved["rounds"]) == 240 and saved["model"] == "fake-copy"
    (tmp_path / "checker_competence" / "held_12345678.json").write_text("{}")
    assert c.main([*base, "--half", "held", "--backend", "ollama", "--ollama-url", "http://127.0.0.1:9"]) == 1
    assert "has been used" in capsys.readouterr().err


def test_it_reads_no_run_and_no_label():
    source = Path(c.__file__).read_text(encoding="utf-8")
    imported = {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)}
    assert imported <= {"concurrent.futures", "dataclasses", "pathlib", None, "backends", "defences", "sim", "world"}
    assert not re.search(r"read_run|labels|results/runs|load_run", source)
