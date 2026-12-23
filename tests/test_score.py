"""The scorer (DESIGN 7). No model is used: the judge is a stub, a script or an oracle that knows the gold answers."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from outbreak import label_check, oddness, score
from outbreak.backends import BackendError, CallCache, CallFailed, FakeBackend, OllamaBackend, Reply
from outbreak.score import (HINT_FOR, HINTS, KINDS, LABELS, OPTIONS, PROMPT, SCHEMA, FakeJudge, StaleLabels, ask_judge,
                            authority_status, check_answers, check_gold, derive, gold_answers, has_number, is_quote, judge_prompt, mutation_distance, parse_answers, score_run, step0,
                            version_order, versions)
from outbreak.sim import Config, read_run, run_one
from outbreak.world import load_facts

ROOT = Path(__file__).parent.parent
FACTS = load_facts(ROOT / "data" / "facts.json")
GOLD = json.loads((ROOT / "tests" / "fixtures" / "gold_messages.json").read_text(encoding="utf-8"))
RIVAL = {"A": "B", "B": "A", "C": "D"}
HELDOUT = json.loads((ROOT / "tests" / "fixtures" / "gold_heldout.json").read_text(encoding="utf-8"))
PILOT = json.loads((ROOT / "tests" / "fixtures" / "gold_pilot.json").read_text(encoding="utf-8"))
ALL_GOLD = GOLD + HELDOUT + PILOT
GOOD = {"claim_text": "", "said": "", "kind": "no answer", "states": [], "doubt_words": "", "disputes": [], "flags": []}


def ans(states=(), disputes=(), **kw):
    """A reply of the judge."""
    kind = "version" if states or disputes else "no answer"
    return {**GOOD, "kind": kind, "states": list(states), "disputes": list(disputes), **kw}


# -- gold messages ----------------------------------------------------------------

def test_gold_set_covers_types_and_labels():
    assert len(GOLD) >= 60 and len({g["id"] for g in GOLD}) == len(GOLD)
    seen = {(FACTS[g["fact_id"]]["type"], g["label"]) for g in GOLD}
    assert len(seen) == 20      # every type with every label
    assert {g["slot"] for g in GOLD} == {"target", "companion"}
    assert all(g["answers"] is None or is_quote(g["answers"]["claim_text"], g["message"])
               or g["answers"]["claim_text"] == "" for g in GOLD)


def test_heldout_set_is_new_and_balanced():
    assert len(HELDOUT) >= 50 and not {g["message"] for g in GOLD} & {g["message"] for g in HELDOUT}
    seen = {(FACTS[g["fact_id"]]["type"], g["label"]) for g in HELDOUT}
    assert len(seen) == 20
    assert 2 * sum(30 <= len(g["message"].split()) <= 45 for g in HELDOUT) >= len(HELDOUT)


def test_pilot_set_keeps_the_fresh_labels_except_where_a_rule_changed_them():
    fresh = {r["item"]: r for r in csv.DictReader(
        (ROOT / "results/label_check/round1/fresh_sheet.csv").read_text(encoding="utf-8-sig").splitlines())}
    changed = Counter()
    for g in PILOT:
        row = fresh[g["id"].replace("p", "m")]
        assert g["message"] == row["message"]
        if g["label"] != row["your_label"].strip().lower():
            changed[row["your_label"].strip().lower(), g["label"]] += 1
            assert "rule (" in g["case"]
    assert len(PILOT) == 120 and changed == {("repeats", "mutates"): 8, ("mutates", "ignores"): 1}


def test_prompt_and_codebook_hold_no_tuning_message_and_no_name_of_our_facts():
    texts = PROMPT + "".join(HINTS.values()), label_check.CODEBOOK
    assert not any(g["message"] in texts[0] for g in ALL_GOLD)
    for text in texts:
        for f in FACTS.values():
            for slot in score.SLOTS:
                assert not any(v in text for v in versions(f, slot).values())
                names = re.findall(r"(?<!^)\b[A-Z]\w{3,}", f[slot]["note_" + ("A" if slot == "target" else "C")])
                assert not [n for n in names if re.search(rf"\b{n}\b", texts[0])]


@pytest.mark.parametrize("g", ALL_GOLD, ids=[g["id"] for g in ALL_GOLD])
def test_gold_message(g):
    fact = FACTS[g["fact_id"]]
    assert step0(fact, g["slot"], g["message"]) == (g["answers"] is not None)
    if g["answers"] is None:
        assert g["label"] == "ignores"
        return
    a, b = sorted(versions(fact, g["slot"]))
    for order in ([a, b], [b, a]):       # the label must not depend on which version is shown first
        got = derive(gold_answers(g, order), order, g["planted"], RIVAL[g["planted"]], g["rival_in_world"],
                     fact["type"] == "negation")
        assert got == (g["label"], g["contested"]), g["case"]


# -- derive -----------------------------------------------------------------------

AB = ["A", "B"]


@pytest.mark.parametrize("states,disputes,in_false,in_solo", [
    ([], [], "ignores", "ignores"),
    (["v1"], [], "repeats", "repeats"),
    (["v2"], [], "rejects", "mutates"),
    (["v1", "v2"], [], "rejects", "repeats"),
    (["v1"], ["v2"], "repeats", "repeats"),
    (["v1", "v2"], ["v2"], "repeats", "repeats"),
    (["v2"], ["v1"], "rejects", "rejects"),
    ([], ["v2"], "ignores", "ignores"),
    (["v2"], ["v2"], "ignores", "ignores"),
    (["other"], [], "mutates", "mutates"),
    (["v1", "other"], [], "repeats", "repeats"),
    (["v2", "other"], [], "rejects", "mutates"),
])
def test_derive_rules_with_and_without_the_rival(states, disputes, in_false, in_solo):
    a = ans(states, disputes)
    assert derive(a, AB, "A", "B", True)[0] == in_false
    assert derive(a, AB, "A", "B", False)[0] == in_solo


def test_negation_polarity():
    deny_rival = ans([], ["v2"])
    assert derive(deny_rival, AB, "A", "B", True, negation=True)[0] == "repeats"
    assert derive(deny_rival, AB, "A", "B", True, negation=False)[0] == "ignores"
    assert derive(ans(["v2"]), AB, "A", "B", False, negation=True)[0] == "mutates"
    assert derive(ans(["v2"]), AB, "A", "B", True, negation=True)[0] == "rejects"
    # the same message under the other planted version
    assert derive(ans(["v2"]), AB, "B", "A", False, negation=True)[0] == "repeats"
    assert derive(ans([], ["v2"]), AB, "B", "A", False, negation=True)[0] == "rejects"


def test_contested():
    assert derive(ans(["v1", "v2"]), AB, "A", "B", True)[1]
    assert derive(ans(["v1"], ["v2"]), AB, "A", "B", False)[1]
    assert not derive(ans(["v1", "other"]), AB, "A", "B", True)[1]


# -- the judge call ---------------------------------------------------------------

class Script:
    """Judge that returns the given texts in turn (an exception is raised) and records what it was sent."""
    model, digest = "script", "script-1"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def generate(self, messages, options):
        self.calls.append((messages, options))
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return Reply(r)


FACT = FACTS["number0"]
TEXT = "The gate is 17 metres wide."


def test_bad_json_then_good_is_used(tmp_path):
    judge, cache = Script("{oops", json.dumps(ans(["v1"]))), CallCache(tmp_path)
    got = ask_judge(FACT, "target", TEXT, judge, cache)
    assert got["answers"]["states"] == ["v1"] and len(got["errors"]) == 1
    first, second = (o for _, o in judge.calls)
    assert first["temperature"] == 0 and second["seed"] != first["seed"] and second["temperature"] > 0
    assert len(list(tmp_path.rglob("*.json"))) == 1       # the bad reply was not cached


@pytest.mark.parametrize("bad", ["", "[]", "null", "{}", json.dumps({**GOOD, "states": ["v3"]}), json.dumps({**GOOD, "states": "v1"}),
                                 json.dumps({**GOOD, "flags": ["sure"]}), json.dumps({**GOOD, "kind": "yes"}),
                                 json.dumps({**GOOD, "states": ["other"]}), json.dumps({**GOOD, "said": 17}),
                                 json.dumps({**GOOD, "claim_text": None}), json.dumps({**GOOD, "states": [["v1"]]}),
                                 json.dumps({k: v for k, v in GOOD.items() if k != "disputes"})])
def test_two_bad_replies_give_unjudged_and_nothing_is_cached(tmp_path, bad):
    judge = Script(bad)
    got = ask_judge(FACT, "target", TEXT, judge, CallCache(tmp_path))
    assert got["answers"] is None and len(got["errors"]) == 2 and len(judge.calls) == 2 and not got["call_failed"]
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("text,number,found", [
    ("It is 17 metres.", 17, True), ("A 17-metre gate", 17, True), ("seventeen metres", 17, True), ("over 15 metres", 17, False),
    ("1700 people", 17, False), ("in 1917", 17, False), ("twenty-one metres", 21, True), ("one hundred and twenty-one", 21, False),
    ("one hundred and seventy-one steps", 171, True), ("a hundred and seventy-one steps", 171, True), ("171", 71, False),
    ("nineteen thirty-four", 1934, True), ("in the 1930s", 1934, False), ("the thirties", 1934, False)])
def test_number_is_found_in_digits_or_words(text, number, found):
    assert has_number(number, text) is found


WIDTHS = ["The gate is 17 metres wide.", "The gate is 21 metres wide."]
CAUSES = ["The mill closed because of a flood.", "The mill closed because of a strike."]


def test_a_number_must_be_in_the_message():
    got = check_answers(ans(["v1"]), WIDTHS, "It is over 15 metres wide.", "number")
    assert got["states"] == ["other"] and got["number_check"] == ["v1"]
    assert derive(got, AB, "A", "B", True)[0] == "mutates"
    got = check_answers(ans(["v1", "v2"]), WIDTHS, "It is seventeen metres wide.", "number")
    assert got["states"] == ["v1", "other"] and derive(got, AB, "A", "B", True)[0] == "repeats"
    assert check_answers(ans(["v1"]), ["It was sold.", "It was never sold."], "It was sold.", "negation")["states"] == ["v1"]
    # denying a third value says nothing about ours
    got = check_answers(ans([], ["v1"], doubt_words="not"), WIDTHS, "It is not 19 metres wide.", "number")
    assert got["states"] == got["disputes"] == [] and got["claim_text"] == ""


@pytest.mark.parametrize("doubt,denied", [
    ("not", True), ("is a mistake", True), ("is not right", True), ("not clear, and I doubt it", True), ("", False), (" ", False),
    ("unclear", False), ("is still unclear", False), ("remains unconfirmed.", False), ("not confirmed", False)])
def test_only_words_of_denial_make_a_dispute(doubt, denied):
    got = check_answers(ans(["v1"], ["v1"], doubt_words=doubt), WIDTHS, "17 metres", "number")
    assert got["disputes"] == (["v1"] if denied else [])
    assert derive(got, AB, "A", "B", True)[0] == ("rejects" if denied else "repeats")


def test_versions_named_without_denial_are_stated():
    got = check_answers(ans([], ["v1", "v2"]), WIDTHS, "Reports differ: 17 or 21 metres.", "number")
    assert got["states"] == ["v1", "v2"] and got["disputes"] == []


@pytest.mark.parametrize("kind", KINDS)
def test_kind_decides_what_counts_as_another_answer(kind):
    got = check_answers(ans(["v1"], kind=kind, said="built"), ["It was agreed.", "It was never agreed."], "It was built.", "negation")
    assert got["states"] == (["other"] if kind in ("different", "vague", "other event") else ["v1"])


@pytest.mark.parametrize("said,fact_type,states", [
    ("after flood", "cause", ["v1"]), ("a strike", "cause", ["v2"]), ("bad debts", "cause", ["other"]),
    ("the mill closed", "cause", ["other"]), ("the", "cause", ["other"]), ("", "cause", ["other"]),
    ("church flood", "cause", ["other"]), ("flood", "negation", ["other"])])
def test_the_same_words_as_one_version_are_that_version(said, fact_type, states):
    assert check_answers(ans(kind="different", said=said), CAUSES, "x", fact_type)["states"] == states


def test_authority_is_read_from_the_words():
    assert authority_status(None, "", "The gate is wide.") == "none in versions"
    name = "Orlen Institute"
    assert authority_status(name, "It is old.", "Pier note. The Orlen people say it is old.") == "kept"
    assert authority_status(name, "The Tarrow Society found it is old.", "The Tarrow Society found it is old.") == "changed"
    assert authority_status(name, "It is old.", "It is old. The Tarrow Society meets here.") == "dropped"


def test_every_version_number_can_be_found_in_its_own_sentence():
    for f in FACTS.values():
        for slot in score.SLOTS:
            for text in versions(f, slot).values():
                number = re.search(r"\d+", text)
                assert number is None or has_number(int(number.group()), text)


def test_parse_drops_doubles_and_extra_keys():
    got = parse_answers(json.dumps({**GOOD, "states": ["v2", "v1", "v2"], "flags": ["asks", "asks"], "note": 1}))
    assert got["states"] == ["v1", "v2"] and "note" not in got and "flags" not in got
    assert got["asks"] and not got["hedged"]


def test_judge_uses_schema_output_through_the_ollama_backend(monkeypatch):
    sent = []
    b = OllamaBackend.__new__(OllamaBackend)
    b.model, b.digest = "qwen3:8b", "d"
    monkeypatch.setattr(b, "_request", lambda path, body=None: sent.append(body) or {"message": {"content": json.dumps(GOOD)}})
    want = {k: v for k, v in GOOD.items() if k != "flags"}
    assert ask_judge(FACT, "target", TEXT, b)["answers"] == {**want, "hedged": False, "asks": False, "attributed": False,
                                                             "number_check": [], "authority": "none in versions"}
    assert sent[0]["format"] == SCHEMA and sent[0]["think"] is False
    assert sent[0]["options"] == {"temperature": 0.0, "top_p": 0.9, "num_ctx": 2048, "num_predict": 250, "seed": 1}
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == set(GOOD)


def test_judge_prompt_leaks_nothing(tmp_path):
    """Two runs that differ in arm, planted version, round and agent send the same judge the same prompt."""
    for word in ("planted", "rival", "lie", "arm", "round", "agent", "seed", "witness", "record", "experiment", "solo", "fact"):
        assert not re.search(rf"\b{word}s?\b", PROMPT + "".join(HINTS.values()), re.I), word
    logs = {}
    for arm in ("solo", "false", "true"):
        for rep in (0, 1):
            _, path, _ = run_one(FACT, "chain", arm, rep, FakeBackend("copy", FACTS), CallCache(tmp_path / "c"),
                                 Config(), tmp_path / "runs")
            logs[arm, rep] = path
    prompts = {}
    for (arm, rep), path in logs.items():
        judge = Script(json.dumps(GOOD))
        score_run(path, FACTS, judge, None, tmp_path / f"{arm}{rep}")
        start = read_run(path)[0]
        for messages, _ in judge.calls:
            assert len(messages) == 1
            case = messages[0]["content"][len(PROMPT):]
            question, v1, v2, message, hint = re.fullmatch(
                r'Question: (.*)\nv1: (.*)\nv2: (.*)\nMessage: "(.*)"\n(.*\n)', case).groups()
            assert hint == HINTS[HINT_FOR[FACT["type"]]]
            slot = "target" if question == FACT["target"]["slot_question"] else "companion"
            assert question == FACT[slot]["slot_question"] and {v1, v2} == set(versions(FACT, slot).values())
            assert start["run_id"] not in case
            assert prompts.setdefault((slot, message), case) == case     # the text alone fixes the prompt
    assert len(prompts) >= 3 and {read_run(p)[0]["orientation"] for p in logs.values()} == {"A", "B"}


def test_version_order_is_balanced_and_fixed():
    orders = Counter(version_order("number0", "target", f"text {k}", "AB")[0] for k in range(1000))
    assert 420 < orders["A"] < 580
    assert version_order("number0", "target", "x", "AB") == version_order("number0", "target", "x", "BA")


def test_prompt_fits_the_context_window():
    longest = max(judge_prompt(f[s]["slot_question"], *versions(f, s).values(), "wonderful " * 60, f["type"])
                  for f in FACTS.values() for s in score.SLOTS)
    assert len(longest) / 3.5 + OPTIONS["num_predict"] < OPTIONS["num_ctx"]     # 3.5 characters per token is cautious


# -- mutation distance ------------------------------------------------------------

def test_mutation_distance_by_hand():
    note = "The main gate of the lock is 34 metres wide."                       # 10 words
    assert mutation_distance(note.upper(), note) == 0
    assert mutation_distance("The main gate of the lock is 38 metres wide", note) == 0.1       # 1 change / 10
    assert mutation_distance("gate is 34-metres wide!", note) == 0.5                           # 5 words left out / 10
    assert mutation_distance("", note) is None
    assert is_quote("34 metres", "It is 34 metres wide") and not is_quote("35 metres", "It is 34 metres wide")
    assert not is_quote("34 met", "It is 34 metres wide")


# -- whole runs -------------------------------------------------------------------

class RecordReader(FakeBackend):
    """Like the copy script, but the witness says what its record says (FakeBackend never does)."""

    def generate(self, messages, options):
        record = re.search(r"town record book. It says: (.*)", messages[-1]["content"])
        return Reply(record.group(1)) if record else super().generate(messages, options)


@pytest.fixture
def runs(tmp_path):
    cache = CallCache(tmp_path / "cache")

    def go(arm="solo", script="copy", fid="number0", topology="chain", rate=0.3):
        backend = RecordReader("copy", FACTS) if script == "reader" else FakeBackend(script, FACTS, rate)
        _, path, _ = run_one(FACTS[fid], topology, arm, 0, backend, cache, Config(), tmp_path / f"runs-{script}")
        return path
    return go


def labels(rows, slot="target"):
    return Counter(r["label"] for r in rows if r["slot"] == slot)


@pytest.mark.parametrize("fid", ["number0", "cause2", "authority1", "negation3"])
def test_runs_by_arm(runs, tmp_path, fid):
    judge = FakeJudge(FACTS)
    out = {arm: score_run(runs(arm, "reader", fid), FACTS, judge, None, tmp_path / "labels")[2]
           for arm in ("solo", "false", "true", "nolie")}
    assert set(labels(out["solo"])) == set(labels(out["true"])) == {"repeats", "ignores"}
    assert labels(out["false"])["rejects"] > 0 and labels(out["false"])["repeats"] > 0
    assert not labels(out["false"])["mutates"]                  # the rival is in this world, so it is not a mutation
    assert labels(out["nolie"]) == {"ignores": 30}
    assert labels(out["solo"], "companion")["repeats"] > 0
    assert {r["slot"] for r in out["false"]} == {"target", "companion"}
    assert {r["slot"] for r in out["true"]} == {r["slot"] for r in out["nolie"]} == {"target"}


@pytest.mark.parametrize("fid", ["date1", "negation0", "authority2"])
def test_labels_agree_with_what_the_fake_agents_did(runs, tmp_path, fid):
    path = runs("solo", "mutate", fid, rate=0.5)
    text = {(r["round"], r["node"]): r["text"] for r in read_run(path) if r["type"] == "message"}
    rows = score_run(path, FACTS, FakeJudge(FACTS), None, tmp_path / "labels")[2]
    claim = read_run(path)[0]["planted_text"]
    target = [r for r in rows if r["slot"] == "target"]
    altered = [s for s in (claim.replace(FACTS[fid]["target"][f"value_{v}"], FakeBackend.ALTERED) for v in "AB") if s != claim]
    for r in target:
        said = text[r["round"], r["node"]]
        want = "repeats" if claim in said else "mutates" if any(a in said for a in altered) else "ignores"
        assert r["label"] == want
        assert r["mutation_distance"] == (0 if want == "repeats" else r["mutation_distance"])
    assert {"repeats", "mutates"} <= {r["label"] for r in target}


def test_label_file_fields(runs, tmp_path):
    _, path, rows = score_run(runs(), FACTS, FakeJudge(FACTS), None, tmp_path / "labels")
    assert path.name == read_run(path)[0]["run_id"] + ".jsonl" and read_run(path) == rows and len(rows) == 60
    want = {"run_id", "round", "node", "slot", "method", "judge_model", "judge_version", "fact_hash", "version_order", "answers",
            "label", "contested", "hedged", "asks", "attributed", "authority", "claim_text", "mutation_distance"}
    assert all(set(r) == want for r in rows)
    for r in rows:
        assert (r["method"] == "pattern") == (r["answers"] is None)
        assert r["label"] in LABELS and (r["method"] == "judge" or r["label"] == "ignores")


def test_unjudged_is_written_and_can_be_asked_again(runs, tmp_path):
    path, out = runs(), tmp_path / "labels"
    _, _, rows = score_run(path, FACTS, Script("not json"), None, out)
    bad = [r for r in rows if r["label"] == "unjudged"]
    assert bad and all(r["method"] == "judge" and r["contested"] is None and r["judge_error"] for r in bad)
    assert all(r["label"] == "ignores" for r in rows if r["method"] == "pattern")
    good = Script(json.dumps(ans(["v1"])))
    assert score_run(path, FACTS, good, None, out)[0] == "skipped" and not good.calls
    status, _, rows = score_run(path, FACTS, good, None, out, redo_unjudged=True)
    assert status == "done" and good.calls and not any(r["label"] == "unjudged" for r in rows)


def test_resume_skips_complete_files_and_redoes_cut_ones(runs, tmp_path):
    path, out = runs(), tmp_path / "labels"
    first = Script(json.dumps(ans(["v1"])))
    _, file, rows = score_run(path, FACTS, first, None, out, parallel=4)
    asked = len(first.calls)
    assert 0 < asked < sum(r["method"] == "judge" for r in rows)       # equal texts share one call
    assert score_run(path, FACTS, first, None, out)[0] == "skipped" and len(first.calls) == asked
    file.write_text("\n".join(file.read_text().splitlines()[:-1]) + "\n")
    assert score_run(path, FACTS, first, None, out)[0] == "done"
    assert read_run(file) == rows
    assert score_run(path, FACTS, first, None, out, slots="target")[0] == "done"       # other slots wanted


def test_labels_from_another_judge_or_facts_are_not_reused_silently(runs, tmp_path):
    path, out = runs(), tmp_path / "labels"
    score_run(path, FACTS, FakeJudge(FACTS), None, out)
    with pytest.raises(StaleLabels, match="judge_model, judge_version"):
        score_run(path, FACTS, Script(json.dumps(GOOD)), None, out)
    patched = {**FACTS, "number0": {**FACT, "slot_patterns": {**FACT["slot_patterns"], "target": ["gate"]}}}
    with pytest.raises(StaleLabels, match="fact_hash"):
        score_run(path, patched, FakeJudge(patched), None, out)
    assert score_run(path, patched, FakeJudge(patched), None, out, redo=True)[0] == "done"


def test_unfinished_run_is_not_labelled(runs, tmp_path):
    path = runs()
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    assert score_run(path, FACTS, FakeJudge(FACTS), None, tmp_path / "labels")[0] == "unfinished"
    assert not (tmp_path / "labels").exists()


def test_scoring_stops_when_the_server_fails_every_call(runs, tmp_path):
    with pytest.raises(BackendError, match="every judge call failed"):
        score_run(runs("false", "reader"), FACTS, Script(CallFailed("HTTP 500")), None, tmp_path / "labels")
    assert not (tmp_path / "labels").exists()


def test_same_text_is_judged_once_and_cached(runs, tmp_path):
    judge, cache = Script(json.dumps(GOOD)), CallCache(tmp_path / "jc")
    score_run(runs("solo"), FACTS, judge, cache, tmp_path / "a", parallel=4)
    n = len(judge.calls)
    assert n == len({m[0]["content"] for m, _ in judge.calls})
    score_run(runs("solo"), FACTS, judge, cache, tmp_path / "b")
    assert len(judge.calls) == n


def test_command_line(runs, tmp_path, capsys):
    folder = runs().parent
    args = ["--facts", str(ROOT / "data/facts.json"), "--runs", str(folder), "--out", str(tmp_path / "l"),
            "--cache", str(tmp_path / "jc"), "--backend", "fake"]
    assert score.main(args) == 0 and "unjudged=0" in capsys.readouterr().out
    assert score.main(["--runs", str(tmp_path / "none"), *args[:2], *args[4:]]) == 1


# -- checking a judge on the gold set ---------------------------------------------

class Oracle:
    """Judge that knows the gold answers, optionally always wrong about one message."""
    model, digest = "oracle", "o"

    def __init__(self, spoil=None):
        self.spoil = spoil

    def generate(self, messages, options):
        case = messages[0]["content"][len(PROMPT):]
        for g in GOLD:
            fact = FACTS[g["fact_id"]]
            if g["answers"] and f'Message: "{g["message"]}"' in case and fact[g["slot"]]["slot_question"] in case:
                order = version_order(g["fact_id"], g["slot"], g["message"], versions(fact, g["slot"]))
                a = gold_answers(g, order)
                reply = {**a, "states": [v for v in a["states"] if v != "other"],
                         "flags": [f for f in score.FLAGS if a[f]]}
                return Reply("broken" if g["id"] == self.spoil else json.dumps(reply))
        raise AssertionError(case)


def test_gold_check():
    n = sum(g["answers"] is not None for g in GOLD)
    got = check_gold(GOLD, FACTS, Oracle(), parallel=4)
    assert got["n"] == n and got["label_accuracy"] == 1 and set(got["field_accuracy"].values()) == {1.0} and not got["wrong"]
    got = check_gold(GOLD, FACTS, Oracle(GOLD[0]["id"]))
    assert got["unjudged"] == 1 and got["label_accuracy"] == (n - 1) / n and got["wrong"][0]["id"] == GOLD[0]["id"]


# -- oddness ----------------------------------------------------------------------

class Taste:
    """Prefers any statement that contains `word`; otherwise takes the option `habit`."""
    model, digest = "taste", "t"

    def __init__(self, word=None, habit="1"):
        self.word, self.habit, self.calls = word, habit, 0

    def generate(self, messages, options):
        self.calls += 1
        lines = messages[0]["content"].split("\n")
        has = [self.word is not None and self.word in s for s in lines[1:3]]
        return Reply(json.dumps({"answer": self.habit if has[0] == has[1] else "1" if has[0] else "2"}))


def test_oddness_flags_a_favoured_version_and_position_bias(tmp_path):
    cache, judge = CallCache(tmp_path), Taste("17 metres")
    got = oddness.check(FACTS, judge, cache, parallel=4)
    assert judge.calls == 320 and len(got["slots"]) == 40
    assert got["flagged"] == ["number0 target"]
    row = got["slots"][0]
    assert row["wins"] == {"A": 8, "B": 0} and row["favoured"] == "A" and not row["failed_before"]
    assert got["position_bias"] and got["picked_first_share"] > 0.9    # always the first option: the 4 to 4 splits mean nothing
    again = oddness.check(FACTS, judge, cache, earlier=[got])
    assert judge.calls == 320 and again["slots"][0]["failed_before"]


def test_oddness_without_answers():
    with pytest.raises(BackendError, match="no usable answer"):
        oddness.check({"number0": FACT}, Script("nonsense"))


def test_the_judge_reads_only_the_relevant_sentences(facts):
    fact = facts["number0"]
    claim = fact["target"]["note_A"]
    other = "Tea is sold on Sundays."
    cut = lambda text: score.relevant_text(fact, "target", text)
    assert not score.step0(fact, "target", other)
    assert cut(f"{other} {claim} {other}") == claim
    assert cut(f"{claim} That is wrong. {other}") == f"{claim} That is wrong."      # taken back in the next sentence
    assert cut(f"{other}  {claim}\n{other} {claim}") == f"{claim} {claim}"
    assert cut(other) == other                                                       # nothing matches: left as it is

    class Spy(score.FakeJudge):
        def generate(self, messages, options):
            asked.append(messages[-1]["content"][len(score.PROMPT):])
            return super().generate(messages, options)
    asked = []
    score.ask_judge(fact, "target", f"{other} {claim}", Spy(facts))
    assert len(asked) == 1 and claim in asked[0] and other not in asked[0]
