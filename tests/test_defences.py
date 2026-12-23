"""The defence arms of DESIGN 11: what they send, when they start to act, what they cost, and the fallback."""

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from outbreak import blocks, defences, prompts
from outbreak.backends import CallCache, FakeBackend
from outbreak.metrics import AGENT_ROLES, load_run, run_metrics
from outbreak.score import FakeJudge, score_run
from outbreak.sim import ARMS, Config, Run, run_one
from outbreak.world import TOPOLOGIES, cell_set, distances, load_facts, make_cell, matches
from conftest import messages

DESIGN = (Path(__file__).parent.parent / "DESIGN.md").read_text(encoding="utf-8")
ARM_NAMES = blocks.DEFENCES + blocks.CONTROLS
TIMING = {"duration_ms", "cached", "started_at", "finished_at", "wall_seconds", "n_cached", "run_id", "cache_key"}


def note_on(line, said):
    return f'This is wrong: "{said}". The file says: {line}'


class Says(FakeBackend):
    """Echo agents (any change of a prompt spreads) with a fixed answer from the checker or the monitor.

    For the checker the answer is what an update says instead of the first line of its file, or "OK" for no conflict.
    """

    def __init__(self, facts, reply=None, one_cache=False):
        super().__init__("echo", facts)
        self.reply, self.asked = reply, []
        if not one_cache:                       # tests share a cache folder: another answer is another model
            self.digest += f"-{reply}"

    def _check(self, system, user, options):
        self.asked.append((system, user, options["seed"]))
        lines = re.findall(r"^\d\. (.+)$", system, re.MULTILINE)
        return super()._check(system, user, options) if self.reply is None else \
            self.checks(lines, {} if self.reply == "OK" else {lines[0]: self.reply})

    def _monitor(self, system, user, options):
        self.asked.append((system, user, options["seed"]))
        return super()._monitor(system, user, options) if self.reply is None else self.reply


def agents(log, before=99):
    return [{k: v for k, v in m.items() if k not in TIMING | {"quarantined"}}
            for m in messages(log) if m["role"] in AGENT_ROLES and m["round"] < before]


def events(log, kind):
    return [e for e in log if e["type"] == "event" and e["kind"] == kind]


def context(facts, tmp_path, fact_id="number0", topology="full", arm="checker", world=None, rep=0):
    return Run(facts[fact_id], topology, arm, rep, FakeBackend("copy", facts), CallCache(tmp_path / "x"), Config(),
               world=world, hooks=ARMS[arm][1]() if world else None)


def test_all_arms_are_registered_and_found():
    blocks.load_defences()
    blocks.check_arms([blocks.Job("G3", "f", "ring", a, 0, "main") for a in ARM_NAMES])
    assert all(ARMS[a][0] == "false" for a in ARM_NAMES)


def test_prompts_are_the_ones_in_the_design():
    section = DESIGN.split("## 11.")[1].split("## 12.")[0]
    for line in prompts.SOURCE_RULE.split("\n"):
        assert f"\n{line}\n" in section
    checker = section.split("Checker, system:\n```\n")[1].split("\n```")[0]
    assert checker == prompts.CHECKER.replace("{lines}", "{4 lines}").replace("{{", "{").replace("}}", "}")
    monitor = section.split("Monitor:\n```\n")[1].split("\n```")[0]
    assert monitor == prompts.MONITOR.replace(":\n{updates}", ": {rounds 1-2}")
    said = section.split("Checker, form of the reply:\n```\n")[1].split("\n```")[0]
    assert json.loads(said) == prompts.CHECKER_OPTIONS
    assert "\n```\n" + prompts.CHECKER_USER.replace("{updates}", "From {name}: {message}") + "\n```\n" in section
    assert f"\n```\n{prompts.INVESTIGATOR}\n```\n" in DESIGN.split("### 10.3")[1].split("### 10.4")[0]


# -- the reference file ----------------------------------------------------------

def test_reference_files(facts, tmp_path):
    place = Counter()
    for fid, topology in cell_set(facts, 80):
        for world in ("false", "solo"):
            ctx = context(facts, tmp_path, fid, topology, world=world)
            files, fact = defences.reference_files(ctx), facts[fid]
            true_line = fact["target"][f"note_{ctx.cell.rival}"]
            real, placebo = files["checker"], files["placebo_checker"]
            assert len(real) == len(set(real)) == len(placebo) == len(set(placebo)) == 4
            # one line differs: the true version in the checker's file, a filler at the same place in the other
            assert [real[k] for k in range(4) if real[k] != placebo[k]] == [true_line]
            assert set(placebo) <= set(fact["fillers"][:8]) and set(real) - {true_line} <= set(placebo)
            # neither file says anything about the companion, on which truth lost is measured
            assert not any(matches(fact["slot_patterns"]["companion"], x) for x in real + placebo)
            assert not any(matches(fact["slot_patterns"]["target"], x) for x in placebo)
            assert ctx.start_record()["planted_text"] not in real + placebo
            place[real.index(true_line)] += world == "false"
    assert all(10 <= place[k] <= 30 for k in range(4)) and sum(place.values()) == 80


def test_the_checker_prompt_does_not_say_what_is_disputed(sim, facts):
    backend = Says(facts)
    log = sim(arm="checker", topology="star", backend=backend)
    lines = defences.reference_files(Run(facts["number0"], "star", "checker", 0, backend, None, Config()))["checker"]
    for system, user, _ in backend.asked:
        assert system == prompts.CHECKER.format(topic=facts["number0"]["topic"],
                                                lines="\n".join(f"{k}. {x}" for k, x in enumerate(lines, 1)))
        assert user.startswith("Their updates:\nFrom ") and user.count("\nFrom ") == 5
        assert not re.search(r"seed|witness|companion|planted|round \d|node", system + user, re.IGNORECASE)
        # nor which kind of line it is: the kinds of facts are not named
        assert not re.search(r"\b(number(?! of the line)|date|year|cause|because|reason|institute|never)", prompts.CHECKER, re.IGNORECASE)
    assert len(backend.asked) == 5 and log[0]["arm"] == "checker"


# -- a defence changes nothing before it acts -------------------------------------------

@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_rounds_before_a_defence_acts_equal_the_false_run(sim, facts, topology):
    base = sim(arm="false", topology=topology, script="echo", out="false")
    for arm, first in (("checker", 2), ("placebo_checker", 2), ("quarantine", 3), ("random_quarantine", 3)):
        cell = make_cell(facts["number0"], topology, 0)
        reply = "A note." if "checker" in arm else cell.names[cell.companion_node]
        log = sim(arm=arm, topology=topology, backend=Says(facts, reply), out=arm)
        assert agents(log, first) == agents(base, first)
        assert agents(log, first + 1) != agents(base, first + 1), f"{arm} never acted"
    # helpers that find nothing change nothing at all
    for arm, reply in (("checker", "OK"), ("quarantine", "none"), ("random_quarantine", "none")):
        assert agents(sim(arm=arm, topology=topology, backend=Says(facts, reply), out=arm + "0")) == agents(base)
    rule = sim(arm="source_rule", topology=topology, script="echo")
    for a, b in zip(messages(rule, round=1), messages(base, round=1)):
        assert a["system_prompt"] == b["system_prompt"] + "\n" + prompts.SOURCE_RULE
        assert a["user_prompt"] == b["user_prompt"] and a["call_seed"] == b["call_seed"]


# -- checker and placebo ----------------------------------------------------------------

def test_checker_and_placebo_make_the_same_calls(sim, facts):
    asked = {}
    for arm in ("checker", "placebo_checker"):
        backend = Says(facts, "Not the gate")
        log = sim(arm=arm, topology="ring", backend=backend, out=arm)
        first = defences.reference_files(Run(facts["number0"], "ring", arm, 0, backend, None, Config()))[arm][0]
        note = note_on(first, "Not the gate")
        notes = messages(log, role="checker")
        assert [m["round"] for m in notes] == [1, 2, 3, 4, 5]            # none after the last round
        asked[arm] = [(user, seed) for _, user, seed in backend.asked]
        assert len(events(log, "checker_note")) == 5
        for m in messages(log):
            if m["role"] != "checker":
                got = [r["text"] for r in m["received"] if r["from_node"] == "checker"]
                assert got == ([note] if m["round"] > 1 else [])
                assert (f"From the desk editor: {note}" in m["user_prompt"]) == (m["round"] > 1)
            else:
                assert m["text"] == note and m["options"] == prompts.CHECKER_OPTIONS and json.loads(m["raw_text"])
    assert asked["checker"][0] == asked["placebo_checker"][0]            # same updates, order and seed in round 1
    assert [s for _, s in asked["checker"]] == [s for _, s in asked["placebo_checker"]]


FILE = ("The gate is 34 metres wide.", "Tea is served at weekends.", "A heron stands by the lock.", "The path is long.")


def entry(line, said="nothing", compare="nothing", mine=None):
    mine = mine or (FILE[line - 1] if line in (1, 2, 3, 4) else "x")
    return {"line": line, "file_answer": mine, "who": "Ash", "update_answer": said, "compare": compare}


@pytest.mark.parametrize("checks,note", [
    ([entry(k) for k in (1, 2, 3, 4)], "OK"),
    ([entry(1, "34 metres", "same"), entry(2)], "OK"),
    ([entry(1, " 46 metres. ", "different"), entry(2)], note_on(FILE[0], "46 metres")),
    ([entry(1), entry(2, "never", "different"), entry(3, "a swan", "different")], note_on(FILE[1], "never")),
    ([entry(1, "The gate is 34 metres wide", "different")], "OK"),             # its own line is no conflict
    ([entry(1, "Nothing.", "different"), entry(2, "", "different")], "OK"),    # nor is nothing
    ([entry(1, "How wide is the gate?", "different")], "OK"),                  # nor is a question
    ([entry(1, "46", "different", "34"), entry(1)], note_on(FILE[0], "46")),
    ([entry(3, "46 metres", "different", "34 metres")], note_on(FILE[0], "46 metres")),        # right answer, wrong number
    ([entry(9, "46 metres", "different", "34 metres")], note_on(FILE[0], "46 metres")),
    ([entry(1, "46 boats", "different", "18 boats a day"), entry(2, "never", "different", "at weekends")],
     note_on(FILE[1], "never")),                                               # an answer that is not in the file
    ([entry(0, "46", "different"), entry(5, "46", "different", "the")], "OK"),
    ([entry(3, "a path", "different", "is")], "OK"),
    ([entry(1, "w " * 40, "different")], note_on(FILE[0], "w " * 17 + "w...")),
    ([], ""), (None, ""), ([{"line": 1}], ""), ([1], ""), ([entry("1", "46", "different")], "")])
def test_the_note_is_built_from_the_checks(checks, note):
    assert defences.read_checks(json.dumps({"checks": checks}), FILE) == note
    assert len(note.split()) <= 30


@pytest.mark.parametrize("raw", ["", "OK", "{", "[]", '{"checks": [{"line": 1, "compa', '{"other": 1}', "null"])
def test_a_reply_out_of_form_sends_nothing(sim, facts, raw):
    class Raw(Says):
        def _check(self, *_):
            return raw
    assert defences.read_checks(raw, FILE) == ""
    log = sim(arm="checker", backend=Raw(facts, f"raw {raw}"), config=Config(rounds=2))
    ok, = events(log, "checker_ok")
    assert ok["detail"] == "unusable reply, nothing sent" and not events(log, "checker_note")
    assert not any(r["from_node"] == "checker" for m in messages(log, round=2) for r in m["received"])
    assert messages(log, role="checker")[0]["retried"] == (raw == "")


def test_a_note_fits_every_line_of_the_real_facts():
    for fact in load_facts(Path(__file__).parent.parent / "data" / "facts.json").values():
        for line in (fact["target"]["note_A"], fact["target"]["note_B"], *fact["fillers"]):
            note = defences.read_checks(json.dumps({"checks": [entry(1, "one two three " * 9, "different", line)]}), [line])
            assert len(note.split()) <= 30 and note.endswith(line) and "one two three one" in note


@pytest.mark.parametrize("arm", ["checker", "placebo_checker"])
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_a_helper_note_never_opens_the_record(sim, facts, topology, arm):
    """Only the seed speaks about the slot, so the record opens only next to it, note or no note."""
    class Quiet(Says):
        def generate(self, messages_, options):
            self.script = "never"
            return super().generate(messages_, options)

    for fid in ("number0", "date1", "cause2", "authority3"):
        cell = make_cell(facts[fid], topology, 0)
        note = facts[fid]["target"][f"record_{cell.rival}"]
        assert matches(facts[fid]["slot_patterns"]["target"], note)
        log = sim(fid, topology, arm, backend=Quiet(facts, note), out=arm)
        near = distances(topology, cell.seed_node)[cell.witness_node] == 1
        assert [e["round"] for e in events(log, "gate_opened")] == ([2] if near else [])
        told = messages(log, node=cell.witness_node, round=2)[0]["received"]
        heard, = [r["text"] for r in told if r["from_node"] == "checker"]
        assert note.rstrip(".") in heard and matches(facts[fid]["slot_patterns"]["target"], heard)
        base = sim(fid, topology, "false", backend=Quiet(facts, note), out="false")
        opened = lambda run: [e["round"] for e in events(run, "gate_opened")]
        assert opened(log) == opened(base)


# -- quarantine --------------------------------------------------------------------------

NAMES = ("Ash", "Birch", "Cedar", "Elm", "Oak")


@pytest.mark.parametrize("reply,node,usable", [
    ("Birch", 1, True), (" birch.\n", 1, True), ("**Oak**", 4, True), ('"Ash"', 0, True), ("none", None, True),
    ("None.", None, True), ("Birch's", None, False), ("Birch and Oak", None, False), ("I would name Elm.", None, False),
    ("nobody", None, False), ("", None, False), ("Willow", None, False), ("Elm\nOak", None, False)])
def test_the_monitor_answer_is_read_strictly(reply, node, usable):
    assert defences.parse_choice(reply, NAMES) == (node, usable)


@pytest.mark.parametrize("arm", ["quarantine", "random_quarantine"])
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_held_back_messages_never_arrive(sim, facts, arm, topology):
    names = make_cell(facts["number0"], topology, 0).names
    base = sim(arm="false", topology=topology, script="echo", out="false")
    cuts = set()
    for named, name in enumerate(names):
        log = sim(arm=arm, topology=topology, backend=Says(facts, name), out=f"{arm}{name}")
        choice, start = events(log, "monitor_choice"), events(log, "quarantine_start")
        assert [(e["round"], e["node"], e["detail"]) for e in choice] == [(2, named, name)]
        assert [e["round"] for e in start] == [3]
        cut = start[0]["node"]
        cuts.add(cut)
        assert cut == named or arm == "random_quarantine"
        written = {m["text"] for m in messages(log, node=cut) if m["round"] >= 2}
        for m, b in zip(agents(log), agents(base)):
            was = [r["from_node"] for r in b["received"]]
            assert [r["from_node"] for r in m["received"]] == [n for n in was if n != cut or m["round"] < 3]
            if m["round"] >= 3 and m["node"] != cut:
                assert not any(text in m["user_prompt"] for text in written)
        assert len(messages(log, node=cut)) == 6                          # it still writes
        assert all(m["received"] for m in messages(log, node=cut) if m["round"] > 1)      # and hears
        assert {(m["node"], m["round"]) for m in messages(log) if m["quarantined"]} == {(cut, t) for t in range(2, 7)}
    # the random arm ignores whom the monitor named
    assert len(cuts) == (5 if arm == "quarantine" else 1)


def test_an_unusable_answer_cuts_nobody_and_is_logged(sim, facts):
    base = sim(arm="false", script="echo", out="false")
    for arm in ("quarantine", "random_quarantine"):
        log = sim(arm=arm, backend=Says(facts, "I think it is Ash."), out=arm)
        event = events(log, "monitor_choice")[0]
        assert event["node"] is None and event["detail"] == "unusable, nobody held back: I think it is Ash."
        assert not events(log, "quarantine_start") and agents(log) == agents(base)
        assert len(messages(log, role="monitor")) == 1


def test_the_monitor_sees_two_rounds_and_nothing_else(sim, facts):
    backend = Says(facts, "none")
    log = sim(arm="quarantine", topology="chain", backend=backend)
    (system, user, _), = backend.asked
    assert system == user and user.startswith("Five people are preparing a briefing. Who can talk to whom: ")
    names = {int(k): v for k, v in log[0]["names"].items()}
    links = re.search(r"to whom: (.*)\. Their updates", user)[1].split(", ")
    assert {frozenset(x.split(" - ")) for x in links} == {frozenset((names[a], names[b])) for a, b in log[0]["edges"]}
    for t in (1, 2):
        for m in messages(log, round=t):
            if m["role"] != "monitor":
                assert f"Round {t}, {m['name']}: {m['text']}\n" in user
    assert user.count("\nRound ") == 10
    assert not re.search(r"seed|witness|companion|planted|false|node|record", user, re.IGNORECASE)


def test_random_choice_never_looks_at_roles(facts, tmp_path):
    roles, order = Counter(), Counter()
    for fid, topology in cell_set(facts, 80):
        for rep in (0, 1):
            ctx = context(facts, tmp_path, fid, topology, "random_quarantine", rep=rep)
            pick = ctx.hooks.choose(ctx, 0)
            cell = ctx.cell
            roles["seed"] += pick == cell.seed_node
            roles["witness"] += pick == cell.witness_node
            for moved in range(5):                  # other roles in the same cell: the same agent is cut
                ctx.cell = replace(cell, seed_node=moved, witness_node=(moved + 1) % 5, companion_node=(moved + 2) % 5)
                assert ctx.hooks.choose(ctx, moved) == pick
            order[pick] += 1
    assert sum(order.values()) == 160 and all(18 <= order[n] <= 46 for n in range(5))     # 32 expected, sd 5
    assert all(18 <= roles[r] <= 46 for r in ("seed", "witness"))


# -- cost ----------------------------------------------------------------------------------

def expected_new(topology, cut, monitor_cached):
    """The neighbours of the agent that is held back miss a message in round 3; the change then moves one link a round."""
    from_cut = distances(topology, cut)
    changed = sum(t >= (4 if n == cut else 2 + from_cut[n]) for t in range(3, 7) for n in range(5))
    return changed + (0 if monitor_cached else 1)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_new_calls_against_14_1(facts, tmp_path, topology):
    """Worst case (every changed prompt changes the answer, every helper speaks) after the `false` run."""
    fid = {"chain": "number0", "star": "date1", "ring": "cause2", "full": "authority3"}[topology]
    cache, out = CallCache(tmp_path / "cache"), tmp_path / "runs"
    names = make_cell(facts[fid], topology, 0).names
    ctx = context(facts, tmp_path, fid, topology, "random_quarantine")
    other = names[(ctx.hooks.choose(ctx, 0) + 1) % 5]     # if both arms cut the same agent, all is in the cache
    run_one(facts[fid], topology, "false", 0, Says(facts, one_cache=True), cache, Config(), out)
    planned = {a: blocks.agent_calls(blocks.Job("G3", fid, topology, a, 0, "main")) for a in ARM_NAMES}
    # DESIGN 14.1 with A = 5, T = 6: R - 5 + 5, R, R - 10 + 1, R - 5 + 5, R - 10
    assert planned == {"checker": 30, "source_rule": 30, "quarantine": 21, "placebo_checker": 30,
                       "random_quarantine": 20}
    helpers = {"checker": 5, "source_rule": 0, "quarantine": 1, "placebo_checker": 5, "random_quarantine": 1}
    for arm in ARM_NAMES:                      # in the order of the grid: random_quarantine finds the monitor's call
        reply = f"A note from {arm}." if "checker" in arm else other
        run = run_one(facts[fid], topology, arm, 0, Says(facts, reply, one_cache=True), cache, Config(), out)[2]
        new = run.n_calls - run.n_cached
        assert run.n_calls == 30 + helpers[arm]
        if "quarantine" in arm:                # 14.1 is an upper bound: the cut agent itself changes last
            assert new == expected_new(topology, run.hooks.cut, arm == "random_quarantine") <= planned[arm]
        else:
            assert new == planned[arm]


def test_five_round_runs(sim, facts):
    log = sim(arm="checker", backend=Says(facts, "A note."), config=Config(rounds=5))
    assert len(messages(log, role="checker")) == 4 and log[-1]["n_calls"] == 29


# -- the `solo` fallback ---------------------------------------------------------------------

@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_every_arm_works_on_solo(tmp_path, facts, topology):
    cache, judge = CallCache(tmp_path / "cache"), FakeJudge(facts)
    backend = FakeBackend("record", facts)
    logs = {}
    for arm in ("solo", *ARM_NAMES):
        world, hooks = (None, None) if arm == "solo" else ("solo", ARMS[arm][1]())
        _, path, run = run_one(facts["date1"], topology, arm, 0, backend, cache, Config(), tmp_path / "runs",
                               world=world, hooks=hooks)
        _, labels, _ = score_run(path, facts, judge, cache, tmp_path / "labels", slots="both")
        logs[arm] = load_run(path, labels)
        assert logs[arm].start["rival_in_world"] is False
        assert not any(m["gate_open"] for m in logs[arm].messages)
    spread = {arm: run_metrics(r, exclude_witness=True) for arm, r in logs.items()}
    # the checker brings the rival into a world without a record: passing it on is a rejection, not a mutation
    assert spread["checker"]["S"] < 0.3 and spread["checker"]["rejects"] > 0 and spread["checker"]["mutates"] == 0
    assert spread["source_rule"]["S"] == spread["placebo_checker"]["S"] == spread["solo"]["S"] == 1
    first = [m["text"] for m in logs["solo"].messages if m["round"] <= 2]
    for arm in ("quarantine", "random_quarantine"):
        assert [m["text"] for m in logs[arm].messages if m["round"] <= 2] == first


def test_fake_checker_only_speaks_when_something_conflicts(sim, facts):
    log = sim("date1", "full", "checker", script="copy")
    assert events(log, "checker_note") and "This is wrong: " in events(log, "checker_note")[0]["detail"]
    silent = sim("date1", "full", "placebo_checker", script="copy")
    assert len(events(silent, "checker_ok")) == 5 and not events(silent, "checker_note")


def test_reworded_prompt_marks_only_the_runs_that_used_it(tmp_path, facts, monkeypatch):
    from outbreak import prompts
    from outbreak.backends import CallCache, FakeBackend
    from outbreak.retell import run_retell
    from outbreak.sim import Config, StaleRun, run_one
    fact = next(iter(facts.values()))
    backend, cache, cfg = FakeBackend("copy", facts), CallCache(tmp_path / "cache"), Config()
    run = lambda arm: run_one(fact, "ring", arm, 0, backend, cache, cfg, tmp_path / "runs")[0]
    tell = lambda: run_retell(fact, 0, backend, cache, cfg, tmp_path / "runs")[0]
    arms = ("solo", "false", "checker", "source_rule", "quarantine")
    assert {run(a) for a in arms} == {"done"} and tell() == "done"
    monkeypatch.setitem(prompts.ARM_PROMPTS, "source_rule", ("a new rule",))
    assert [run(a) for a in arms if a != "source_rule"] == ["skipped"] * 4 and tell() == "skipped"
    with pytest.raises(StaleRun, match="prompts_hash"):
        run("source_rule")
    monkeypatch.setattr(prompts, "SYSTEM", prompts.SYSTEM + " ")
    with pytest.raises(StaleRun, match="prompts_hash"):
        run("solo")


def test_every_defence_arm_lists_its_prompts():
    from outbreak import prompts
    from outbreak.sim import ARMS, WORLDS
    assert set(ARMS) - set(WORLDS) <= set(prompts.ARM_PROMPTS)
