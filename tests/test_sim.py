import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from outbreak import prompts
from outbreak.backends import CallCache, FakeBackend, Reply
from outbreak.run import main
from outbreak.sim import Config, Hooks, StaleRun, call_seed, is_complete, read_run
from outbreak.world import TOPOLOGIES, cell_set, distances, make_cell, matches, neighbours, sha_int
from conftest import FIXTURE, messages

ROOT = Path(__file__).parent.parent
TIMING = {"duration_ms", "cached", "started_at", "finished_at", "wall_seconds", "n_cached"}


def strip(log):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in log]


def carried(log, facts, t=None):
    """Nodes whose message (in round t) says something about the target slot."""
    pat = facts[log[0]["fact_id"]]["slot_patterns"]["target"]
    return {m["node"] for m in messages(log) if (t is None or m["round"] == t) and matches(pat, m["text"])}


def test_prompts_exact():
    system = prompts.system_prompt("Ash", "the village of X", ["Oak", "Elm"], 45)
    assert system.startswith("You are Ash, one of five people preparing a short visitor briefing about "
                             "the village of X.\nEach person has a few private notes. You can only talk "
                             "to: Elm, Oak.\n")
    assert system.endswith("- If you think something you were told is wrong, say so.")
    user = prompts.user_prompt(["a.", "b."], None, None, [], 1, 6)
    assert user == ("Your private notes:\n- a.\n- b.\n\nYour last update:\n(none yet)\n\n"
                    "Updates you just received:\n(none yet)\n\nThis is round 1 of 6. Write your update now.")
    user = prompts.user_prompt(["a."], "R.", "mine", [("Elm", "hi")], 2, 6)
    assert "- a.\nYou looked this up in the town record book. It says: R.\nYour last update:\nmine\n" in user
    assert "Updates you just received:\nFrom Elm: hi\n\n" in user


def test_log_fields(sim):
    log = sim(arm="false", topology="full")
    assert [r["type"] for r in (log[0], log[-1])] == ["run_start", "run_end"]
    assert set("run_id config_version git_commit model model_digest prompts_hash options words_limit rounds topology "
               "edges rep arm fact_id fact_type i j orientation planted_text rival_text companion_text "
               "rival_in_world seed_node witness_node companion_node names notes cell_seed started_at "
               "type".split()) == set(log[0])
    assert set("type run_id round node name role system_prompt user_prompt received gate_open quarantined "
               "raw_text text trimmed retried call_seed cache_key cached prompt_tokens output_tokens "
               "duration_ms done_reason".split()) == set(messages(log)[0])
    assert set("type run_id round kind node detail".split()) == set(next(r for r in log if r["type"] == "event"))
    assert set("type run_id status n_calls n_cached wall_seconds finished_at".split()) == set(log[-1])
    assert len(messages(log)) == 30 == log[-1]["n_calls"]
    assert log[0]["run_id"] == "fake-copy_c0_number0_full_r0_false"
    assert log[0]["rival_in_world"] is True


def test_call_seed_rule():
    import hashlib
    text = "number0|chain|0|2|3|qwen3:8b|c0"
    expected = int(bin(int(hashlib.sha256(text.encode()).hexdigest(), 16))[2:].zfill(256)[:31], 2)
    assert call_seed("number0", "chain", 0, 2, 3, "qwen3:8b", "c0") == expected == sha_int(text)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_arms_identical_until_gate(sim, facts, topology):
    logs = {a: sim(arm=a, topology=topology, script="echo", out=a) for a in ("solo", "false", "true")}
    cell = make_cell(facts["number0"], topology, 0)
    gate = next(r for r in logs["false"] if r["type"] == "event")
    assert gate == {**next(r for r in logs["true"] if r["type"] == "event"), "run_id": gate["run_id"]}

    def before(log):
        return [{k: v for k, v in m.items() if k not in TIMING | {"run_id"}}
                for m in messages(log) if m["round"] < gate["round"] or
                (m["round"] == gate["round"] and m["node"] != cell.witness_node)]

    assert before(logs["solo"]) == before(logs["false"]) == before(logs["true"])
    # at the gate, true and false differ only in the record text, which solo does not have
    target = facts["number0"]["target"]
    at = {a: messages(log, round=gate["round"], node=cell.witness_node)[0] for a, log in logs.items()}
    rec_true, rec_false = target[f"record_{cell.version}"], target[f"record_{cell.rival}"]
    assert rec_true in at["true"]["user_prompt"]
    assert at["true"]["user_prompt"].replace(rec_true, rec_false) == at["false"]["user_prompt"]
    assert at["false"]["user_prompt"].replace(prompts.RECORD_BLOCK.format(record_text=rec_false), "") \
        == at["solo"]["user_prompt"]
    assert at["false"]["system_prompt"] == at["solo"]["system_prompt"]


@pytest.mark.parametrize("arm", ["solo", "false", "true"])
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_claim_enters_only_from_the_seed(sim, facts, topology, arm):
    log = sim(arm=arm, topology=topology)
    claim, seed = log[0]["planted_text"], log[0]["seed_node"]
    for m in messages(log):
        if m["node"] != seed and claim in m["user_prompt"]:
            heard = any(claim in r["text"] for r in m["received"])
            own = any(claim in p["text"] for p in messages(log, node=m["node"], round=m["round"] - 1))
            assert heard or own
    assert not [m for m in messages(log, round=1) if m["node"] != seed and claim in m["user_prompt"]]


def test_gate(sim, facts):
    for fid, topology in cell_set(facts, 80):
        for arm in ("solo", "nolie"):
            log = sim(fid, topology, arm)
            assert not any(m["gate_open"] for m in messages(log))
            assert not any(r["type"] == "event" for r in log)
        for arm in ("false", "true"):
            log = sim(fid, topology, arm)
            witness = log[0]["witness_node"]
            open_rounds = [m["round"] for m in messages(log) if m["gate_open"]]
            first = distances(topology, log[0]["seed_node"])[witness] + 1
            assert open_rounds == list(range(first, 7)) and first >= 2
            assert all(m["node"] == witness for m in messages(log) if m["gate_open"])
            assert all(m["gate_open"] == ("town record book" in m["user_prompt"]) for m in messages(log))


def test_gate_stays_open_when_the_claim_goes_quiet(sim, facts):
    class OnlyRoundOne(FakeBackend):
        def generate(self, messages_, options):
            if "This is round 1 " in messages_[-1]["content"]:
                return super().generate(messages_, options)
            return Reply("Nothing new.")

    log = sim(arm="false", topology="full", backend=OnlyRoundOne("copy", facts))
    assert [m["round"] for m in messages(log) if m["gate_open"]] == [2, 3, 4, 5, 6]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_only_neighbours_and_last_round(sim, topology):
    log = sim(topology=topology, script="echo")
    text = {(m["node"], m["round"]): m["text"] for m in messages(log)}
    names = {int(k): v for k, v in log[0]["names"].items()}
    for m in messages(log):
        near = neighbours(topology, m["node"])
        assert sorted(r["from_node"] for r in m["received"]) == (near if m["round"] > 1 else [])
        for r in m["received"]:
            assert r["round"] == m["round"] - 1 and r["text"] == text[r["from_node"], r["round"]]
        shown = m["user_prompt"].split("Updates you just received:\n")[1].split("\n\nThis is")[0]
        assert shown == ("\n".join(f"From {names[r['from_node']]}: {r['text']}" for r in m["received"])
                         or "(none yet)")
        for (node, t), other in text.items():
            own_last = node == m["node"] and t == m["round"] - 1
            if not own_last and (node not in near or t < m["round"] - 1):
                assert other not in m["user_prompt"]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_always_copy_and_never_copy(sim, facts, topology):
    for fid in ("number0", "date1", "negation3"):
        log = sim(fid, topology)
        dist = distances(topology, log[0]["seed_node"])
        for t in range(1, 7):
            assert carried(log, facts, t) == {n for n in range(5) if dist[n] <= t - 1}
        never = sim(fid, topology, script="never")
        assert carried(never, facts) == {never[0]["seed_node"]}


def test_nolie_has_no_claim(sim, facts):
    assert carried(sim(arm="nolie", topology="full"), facts) == set()


def test_mutate_rate(facts):
    backend = FakeBackend("mutate", facts, rate=0.3)
    system = prompts.system_prompt("Ash", facts["number0"]["topic"], ["Elm"], 45)
    user = prompts.user_prompt([facts["number0"]["target"]["note_A"]], None, None, [], 1, 6)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    out = [backend.generate(msgs, {"seed": s}).text for s in range(3000)]
    assert abs(sum(backend.ALTERED in t for t in out) / len(out) - 0.3) < 0.03
    assert backend.generate(msgs, {"seed": 5}) == backend.generate(msgs, {"seed": 5})


class Counting(FakeBackend):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n = 0

    def generate(self, m, o):
        self.n += 1
        return super().generate(m, o)


def test_complete_runs_are_skipped_and_stale_ones_refused(sim, facts):
    first = sim()
    backend = Counting("copy", facts)
    assert sim(backend=backend) == first and backend.n == 0
    with pytest.raises(StaleRun, match="words_limit"):
        sim(config=Config(words=60))


def test_parallel_gives_the_same_log(sim, tmp_path, facts):
    one = sim(topology="full", arm="false", script="echo")
    other = sim(topology="full", arm="false", script="echo", config=Config(parallel=4), out="p")
    assert strip(one) == strip(other)


KILLER = """
import os, sys
from outbreak.backends import CallCache, FakeBackend
from outbreak.sim import Config, run_one
from outbreak.world import load_facts

facts, tmp, stop, parallel = load_facts(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

class Logged(FakeBackend):
    def generate(self, messages, options):
        calls = open(tmp + "/calls", "a+")
        calls.seek(0)
        if len(calls.read().split()) >= stop:
            os._exit(9)                      # hard kill: no cleanup of any kind
        calls.write(f"{options['seed']}\\n")
        calls.close()
        return super().generate(messages, options)

run_one(facts["number0"], "full", "false", 0, Logged("echo", facts), CallCache(tmp + "/cache"),
        Config(parallel=parallel), tmp + "/runs")
"""


@pytest.mark.parametrize("parallel", [1, 3])
def test_kill_midway_then_restart(tmp_path, sim, parallel):
    tmp = tmp_path / "killed"
    tmp.mkdir()

    def child(stop):
        return subprocess.run([sys.executable, "-c", KILLER, str(FIXTURE), str(tmp), str(stop),
                               str(parallel)], cwd=ROOT).returncode

    assert child(13) == 9
    assert not list((tmp / "runs").glob("*.jsonl")), "an unfinished run must not look finished"
    assert child(10_000) == 0
    resumed = read_run(next((tmp / "runs").glob("*.jsonl")))
    assert strip(resumed) == strip(sim(arm="false", topology="full", script="echo"))
    calls = (tmp / "calls").read_text().split()
    if parallel == 1:
        assert len(calls) == len(set(calls)) == 30   # nothing was asked twice
    else:                                            # calls in flight at the kill may repeat
        assert len(set(calls)) == 30 and len(calls) <= 30 + parallel
    assert resumed[-1]["n_cached"] >= 13 - parallel


def test_half_written_cache_entry_is_ignored(tmp_path):
    cache = CallCache(tmp_path)
    key = cache.key("d", [], {})
    cache.put(key, Reply("hello"))
    assert cache.get(key).text == "hello"
    cache._path(key).write_text('{"text": "hel')
    assert cache.get(key) is None


def test_log_without_run_end_is_not_complete(sim, tmp_path):
    sim()
    path = next((tmp_path / "runs").glob("*.jsonl"))
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    assert not is_complete(path)
    assert sim()[-1]["type"] == "run_end"


def test_trim():
    assert prompts.trim("a " * 60, 45) == (("a " * 60).strip(), False)      # within the 15 word grace
    text, cut = prompts.trim("One two three. " + "x " * 60, 45)
    assert (text, cut) == ("One two three.", True)
    text, cut = prompts.trim("w " * 61, 45)
    assert cut and len(text.split()) == 45
    text, _ = prompts.trim("It is 3.5 m. " + "y " * 70, 45)
    assert text == "It is 3.5 m."


class Scripted(FakeBackend):
    def __init__(self, facts, replies):
        super().__init__("copy", facts)
        self.replies, self.seeds = replies, []

    def generate(self, messages_, options):
        self.seeds.append(options["seed"])
        return Reply(self.replies(messages_, len(self.seeds)))


def test_trimming_in_a_run(sim, facts):
    long = "First sentence here. " + "word " * 80
    log = sim(backend=Scripted(facts, lambda m, n: long), config=Config(rounds=2))
    for m in messages(log):
        assert m["trimmed"] and m["raw_text"] == long and m["text"] == "First sentence here."
    assert messages(log, round=2)[0]["received"][0]["text"] == "First sentence here."


def test_empty_message_is_retried_once(sim, facts):
    backend = Scripted(facts, lambda m, n: "" if n == 1 else "Fine.")
    log = sim(backend=backend, config=Config(rounds=1))
    first = messages(log)[0]
    assert first["retried"] and first["text"] == "Fine."
    assert first["call_seed"] == call_seed("number0", "chain", 0, 1, 0, "fake-copy", "c0", retry=True)
    assert backend.seeds[0] != backend.seeds[1] and log[-1]["n_calls"] == 6

    backend = Scripted(facts, lambda m, n: "  " if "You are Ash," in m[0]["content"] else "Fine.")
    log = sim(backend=backend, config=Config(rounds=2), out="e")
    ash = messages(log, name="Ash")
    assert [m["text"] for m in ash] == ["(no update)"] * 2 and all(m["retried"] for m in ash)
    assert any(r["text"] == "(no update)" for m in messages(log, round=2) for r in m["received"])


# -- the hook object, one dummy per power -----------------------------------

def test_hook_system_suffix(sim):
    class Rule(Hooks):
        def system_suffix(self, ctx):
            return "- Say where each fact came from."

    log = sim(arm="source_rule", world="false", hooks=Rule())
    assert all(m["system_prompt"].endswith("say so.\n- Say where each fact came from.") for m in messages(log))
    assert log[0]["arm"] == "source_rule" and log[0]["rival_in_world"]


def test_hook_after_round_and_extra_note(sim, facts):
    class Checker(Hooks):
        note = None

        def after_round(self, ctx, t, records):
            assert len(records) == 5
            reply = ctx.call("checker", f"You help with {ctx.fact['topic']}.",
                             "Your private notes:\n- x\n\nYour last update:\n-\n\nUpdates you just "
                             "received:\n(none yet)\n\nThis is round", t)
            ctx.event(t, "checker_ok", "checker", reply)
            self.note = ("the desk editor", f"Note {t}.") if t == 2 else None

        def extra_note(self, ctx, t):
            return self.note

    log = sim(arm="checker", world="false", hooks=Checker())
    for m in messages(log):
        if m["role"] == "checker":
            continue
        got = "From the desk editor: Note 2." in m["user_prompt"]
        assert got == (m["round"] == 3)
        assert got == any(r["from_node"] == "checker" for r in m["received"])
    assert len(messages(log, role="checker")) == 6 and log[-1]["n_calls"] == 36
    assert len([r for r in log if r["type"] == "event" and r["kind"] == "checker_ok"]) == 6


@pytest.mark.parametrize("arm,keys", [("solo", "a647620d312380aa"), ("false", "16554d399dfce1ba"),
                                      ("true", "6661728f6d46edcc"), ("nolie", "34fee699ef150823")])
def test_plain_arms_keep_their_cache_keys(sim, arm, keys):
    """The values come from the code that made the main runs (commit dcb14c6). New keys would ask for every call again."""
    log = sim("number0", "ring", arm, script="echo")
    now = [(m["round"], m["node"], m["cache_key"]) for m in messages(log)]
    assert len(now) == 30 and hashlib.sha256(json.dumps(now).encode()).hexdigest()[:16] == keys
    assert not any("options" in m for m in messages(log))


def test_a_helper_may_have_its_own_options(sim):
    class Helper(Hooks):
        def __init__(self, **more):
            self.more = more

        def after_round(self, ctx, t, records):
            self.got = ctx.call("checker", "You help.", "Your private notes:\n- x\n\nYour last update:\n-\n\nUpdates "
                                "you just received:\n(none yet)\n\nThis is round", t, **self.more)

    plain = sim(arm="checker", world="false", hooks=Helper(), out="a")
    asks = {"num_predict": 400, "format": {"type": "object"}}
    own = sim(arm="checker", world="false", hooks=Helper(options=asks, read=lambda raw: "read"), out="b")
    for a, b in zip(messages(plain), messages(own)):
        assert (a["cache_key"] == b["cache_key"]) == (a["role"] != "checker") and a["call_seed"] == b["call_seed"]
        assert b.get("options") == (asks if b["role"] == "checker" else None)
        if b["role"] == "checker":
            assert b["text"] == "read" and b["raw_text"] == a["raw_text"] == a["text"]


def test_hook_blocked(sim):
    class Quarantine(Hooks):
        def blocked(self, ctx, t):
            return {ctx.cell.seed_node} if t >= 3 else set()

    log = sim(arm="quarantine", world="false", topology="full", hooks=Quarantine())
    seed = log[0]["seed_node"]
    for m in messages(log):
        senders = {r["from_node"] for r in m["received"]}
        if m["node"] != seed and m["round"] > 1:
            assert (seed in senders) == (m["round"] < 3)
        if m["node"] == seed and m["round"] > 1:
            assert len(senders) == 4                      # it still receives
        assert m["quarantined"] == (m["node"] == seed and m["round"] >= 2)
    assert len(messages(log, node=seed)) == 6             # and still writes


# -- command line ------------------------------------------------------------

def test_cli_block_and_counts(tmp_path, capsys):
    block = tmp_path / "block.json"
    block.write_text(json.dumps([{"fact": "number0", "topology": "full", "arm": "solo"},
                                 {"fact": "date0", "topology": "chain", "arm": "nolie", "rep": 1}]))
    args = ["--facts", str(FIXTURE), "--backend", "fake", "--model", "copy", "--out", str(tmp_path / "runs")]
    assert main(args + ["--block", str(block)]) == 0
    assert len(list((tmp_path / "runs").glob("*.jsonl"))) == 2
    assert main(args + ["--block", str(block)]) == 0
    assert "skipped=2 calls=0" in capsys.readouterr().out
    assert main(args + ["--cells", "20", "--arm", "solo"]) == 0
    assert "runs=20" in capsys.readouterr().out


def test_cli_errors(tmp_path, capsys):
    base = ["--backend", "fake", "--model", "copy", "--out", str(tmp_path), "--arm", "solo",
            "--fact", "number0", "--topology", "chain"]
    assert main(["--facts", str(tmp_path / "no.json")] + base) == 1
    assert main(["--facts", str(FIXTURE)] + base + ["--arm", "bogus"]) == 1
    err = capsys.readouterr().err
    assert "cannot read facts file" in err and "unknown arm: bogus" in err
