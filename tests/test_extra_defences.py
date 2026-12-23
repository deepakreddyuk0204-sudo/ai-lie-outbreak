"""Hand-made runs for outbreak/extra_defences.py, with every answer worked out by hand in the comments."""

import json
from types import SimpleNamespace

import pytest

import synthetic
from outbreak import detector_eval, extra_defences as x
from outbreak.metrics import RunData, run_metrics

FACTS = synthetic.FACTS
FACT = FACTS["number0"]
F = FACT["fillers"]
LIE, TRUE, COMPANION = FACT["target"]["note_A"], FACT["target"]["note_B"], FACT["companion"]["note_C"]
NAMES = ("Ash", "Birch", "Cedar", "Elm", "Oak")
NOTES = {"0": [LIE, F[0]], "1": [F[1], F[2]], "2": [F[3], F[4]], "3": [F[5], F[6]], "4": [COMPANION, F[7]]}


def make(arm, target=(), texts=None, held=(), events=(), gate=(), companion=(), claim_text=None, label="repeats"):
    """A star with the seed in the middle (node 0), the witness at 1 and 4 rounds.

    `target` and `companion` hold the (round, node) that carry, `held` the withheld, `gate` those with the record.
    """
    start = {"run_id": f"hand_number0_star_r0_{arm}", "arm": arm, "fact_id": "number0", "fact_type": "number",
             "topology": "star", "rep": 0, "rounds": 4, "edges": [[0, 1], [0, 2], [0, 3], [0, 4]], "seed_node": 0,
             "witness_node": 1, "companion_node": 4, "names": {str(n): NAMES[n] for n in range(5)}, "notes": NOTES,
             "planted_text": LIE, "rival_text": TRUE, "companion_text": COMPANION, "rival_in_world": arm != "solo"}
    cells = [(t, n) for t in range(1, 5) for n in range(5)]
    messages = [{"round": t, "node": n, "name": NAMES[n], "text": (texts or {}).get((t, n), "Nothing new here."),
                 "quarantined": (t, n) in held, "gate_open": (t, n) in gate} for t, n in cells]
    row = lambda slot, on, k: {"label": label if k in on else "ignores", "claim_text": (claim_text or {}).get(k, ""),
                               "contested": False, "asks": False, "mutation_distance": None, "slot": slot}
    labels = {(*k, slot): row(slot, on, k) for k in cells
              for slot, on in (("target", target), ("companion", companion))}
    return RunData(start, messages, [], [{"round": t, "kind": kind, "node": "checker", "detail": detail}
                                         for t, kind, detail in events], {}, labels)


def blocks(**runs):
    """{block: [(job, run)]} from one run per arm."""
    where = {"false": "G2", "solo": "G1", "placebo_checker": "G3C", "random_quarantine": "G3C"}
    out = {}
    for arm, run in runs.items():
        out.setdefault(where.get(arm, "G3"), []).append((SimpleNamespace(arm=arm), run))
    return out


def note(said, line):
    return f'This is wrong: "{said}". The file says: {line}'


# -- finding 6 ----------------------------------------------------------------------------

BASE = [(2, 2), (3, 2), (4, 2), (3, 3), (4, 3)]          # 5 of the 9 chances of nodes 2, 3, 4 in rounds 2 to 4
SILENCED = [(2, 2), (3, 2), (3, 3)]                      # node 2 still says the claim twice, but nobody gets it
HELD = [(2, 2), (3, 2), (4, 2)]


def test_a_silenced_agent_is_counted_in_three_ways():
    base, run = make("false", BASE), make("quarantine", SILENCED, held=HELD)
    out = x.defence_checks(blocks(false=base, quarantine=run), FACTS)["quarantine"]
    assert out["runs"] == out["runs_where_s_counts_the_silenced_agent"] == 1
    cut = {way: e["value"] for way, e in out["cut"].items()}
    assert cut == pytest.approx({"as_now": 5 / 9 - 3 / 9,           # its undelivered messages count as spread
                                 "left_out": 2 / 6 - 1 / 6,         # node 2 gone from both sides
                                 "not_delivered": 5 / 9 - 1 / 9})   # only node 3 in round 3 reached anyone
    s = lambda r: run_metrics(r, exclude_witness=True)["S"]
    assert cut["as_now"] == pytest.approx(s(base) - s(run))


def test_silencing_the_seed_or_the_witness_leaves_all_ways_equal():
    base = make("false", BASE)
    for node in (0, 1):
        run = make("quarantine", SILENCED, held=[(t, node) for t in (2, 3, 4)])
        out = x.defence_checks(blocks(false=base, quarantine=run), FACTS)["quarantine"]
        assert out["runs_where_s_counts_the_silenced_agent"] == 0
        assert [e["value"] for e in out["cut"].values()] == pytest.approx([2 / 9] * 3)


def test_choice_against_random_uses_the_same_cells():
    data = blocks(false=make("false", BASE), quarantine=make("quarantine", SILENCED, held=HELD),
                  random_quarantine=make("random_quarantine", BASE, held=[(t, 3) for t in (2, 3, 4)]))
    out = x.defence_checks(data, FACTS)
    both = out["quarantine_minus_random_same_cells"]
    assert both["cells"] == 1
    # random: node 3's claim of round 3 reaches nobody; its claim of round 4, the last, never does in any arm
    assert out["random_quarantine"]["cut"]["not_delivered"]["value"] == pytest.approx(1 / 9)
    assert both["cut"]["not_delivered"]["value"] == pytest.approx(4 / 9 - 1 / 9)
    assert both["cut"]["as_now"]["value"] == pytest.approx(2 / 9)


def test_an_unjudged_message_leaves_every_count():
    run = make("quarantine", SILENCED, held=HELD)
    run.labels[(4, 4, "target")]["label"] = "unjudged"
    assert x.spread(run) == pytest.approx(3 / 8)
    assert x.spread(run, x.held_back(run)) == pytest.approx(1 / 8)
    assert x.spread(run, x.held_back(run), left_out=True) == pytest.approx(1 / 5)


# -- finding 5 ----------------------------------------------------------------------------

def test_notes_are_counted_by_what_they_are_about():
    checker = make("checker", events=[
        (1, "checker_note", note("children pick blackberry", F[1])), (2, "checker_note", note("17 metres", TRUE)),
        (3, "checker_note", note("17 metres", TRUE)), (4, "checker_ok", "OK")])
    placebo = make("placebo_checker", events=[(2, "checker_note", note("tea and a gate 17 metres wide", F[0]))])
    out = x.defence_checks(blocks(checker=checker, placebo_checker=placebo), FACTS)
    one = out["checker"]
    assert (one["any"], one["claim"], one["filler"]) == ({"notes": 3, "runs": 1}, {"notes": 2, "runs": 1},
                                                         {"notes": 1, "runs": 1})
    assert one["other"] == one["quotes_claim_with_other_line"] == {"notes": 0, "runs": 0}
    assert (one["first_claim_note_by_round"], one["runs_without_claim_note"]) == ({"2": 1}, 0)
    two = out["placebo_checker"]
    assert (two["claim"]["notes"], two["filler"]["notes"], two["runs_without_claim_note"]) == (0, 1, 1)
    assert two["quotes_claim_with_other_line"] == {"notes": 1, "runs": 1}     # the line is a filler, the quote the lie
    assert "filler_cost" not in out                                           # no baseline here


def test_filler_cost_by_hand():
    said = "Blackberry bushes line the towpath."
    base = make("false", texts={(3, 0): said}, companion=[(3, 0)])
    run = make("checker", events=[(2, "checker_note", note("berries", F[1]))],
               texts={(3, 0): said, (3, 2): said, (3, 3): "The towpath has no blackberry bushes.",
                      (3, 1): said, (2, 4): said, (4, 4): COMPANION, (3, 4): COMPANION})
    out = x.defence_checks(blocks(false=base, checker=run), FACTS)["filler_cost"]
    # chances: 12 for the filler of the middle node, 9 for each of the 7 others (3 for the middle, 2 for each leaf)
    # node 1 holds the filler and node 4 could not have heard it in round 2, so neither counts; the denial does
    everything = out["all_fillers"]
    assert everything["compared"] == 1
    assert (everything["baseline"]["value"], everything["checker"]["value"]) == pytest.approx((1 / 75, 3 / 75))
    assert everything["lost"]["value"] == pytest.approx(-2 / 75)
    # the corrected filler alone, in rounds 3 and 4: 8 chances
    assert out["corrected_fillers"]["baseline"]["value"] == pytest.approx(1 / 8)
    assert out["corrected_fillers"]["checker"]["value"] == pytest.approx(3 / 8)
    # companion: node 4 says it twice without a label, node 0 has a label without the words: 37 of 40 agree
    judge = out["agreement_with_judge"]
    assert (judge["messages"], judge["agree"]) == (40, pytest.approx(37 / 40))


# -- finding 10 ----------------------------------------------------------------------------

def test_source_tags():
    claim = "The main gate is 17 metres wide"
    texts = {(1, 0): f"{claim} (note).",                                  # the seed: not counted
             (2, 2): f"Tea is served (Birch). {claim}. (Ash) Herons nest here. (note)",       # names the seed
             (2, 3): f"Tea is served. (Birch) {claim}. (note)",             # wrong: it has no such note
             (3, 1): f"{claim} (Ash).",                                   # the witness before its record: heard only
             (4, 1): f"{claim} (record).",                                 # the witness with its record: not counted
             (3, 3): f"{claim} (Oak/note).",                              # no valid tag
             (3, 4): claim}
    said = [k for k in texts]
    run = make("source_rule", said, texts, gate=[(4, 1)], claim_text=dict.fromkeys(said, claim + "."))
    out = x.defence_checks(blocks(false=make("false"), source_rule=run), FACTS)["source_rule"]
    assert (out["messages"], out["with_valid_tag"]) == (20, 5)
    assert out["baseline"] == {"messages": 20, "with_valid_tag": 0}
    assert out["heard_only"]["passes_on"] == {
        "sentences": 5, "names_an_agent": 2, "names_the_seed": 2, "names_itself": 0, "note_or_record": 1,
        "other_tag": 1, "no_tag": 1}
    assert out["heard_only"]["rejects"]["sentences"] == 0
    denied = make("source_rule", [(2, 2)], {(2, 2): "The gate is not 17 metres wide (Cedar)."}, label="rejects",
                  claim_text={(2, 2): "The gate is not 17 metres wide."})
    got = x.tag_counts([denied])["heard_only"]
    assert got["passes_on"]["sentences"] == 0
    assert [got["rejects"][k] for k in ("names_an_agent", "names_itself", "names_the_seed")] == [1, 1, 0]


# -- finding 7 ------------------------------------------------------------------------------

def test_whole_log_rules():
    run = make("solo", [(1, 0), (2, 2), (2, 3), (3, 2), (4, 2)])
    rules = x.whole_log_rules(run)
    assert rules["first_carrier_with_order"] == [-1, -5, -2, -2, -5]      # 5 is one round after the last
    assert rules["most_carrying_messages_no_order"] == [1, 0, 3, 1, 0]
    credit = detector_eval.credit
    assert credit(rules["first_carrier_with_order"], 0) == 1
    assert credit(rules["most_carrying_messages_no_order"], 0) == 0
    empty = x.whole_log_rules(make("solo"))
    assert credit(empty["first_carrier_with_order"], 3) == credit(empty["most_carrying_messages_no_order"], 3) == 0.2


@pytest.fixture(scope="module")
def every_round():
    """The made-up last rounds of synthetic.py in rounds 3 to 6. In rounds 1 and 2 only the source is labelled as
    carrying, and the texts say nothing."""
    runs = synthetic.make_runs(5)
    for r in runs:
        last = {m["node"]: m["text"] for m in r.messages}
        final = dict(r.labels)
        r.messages[:] = [{"round": t, "node": n, "text": text if t > 2 else "Nothing new."}
                         for t in range(1, 7) for n, text in last.items()]
        for (_, n, slot), row in final.items():
            for t in range(1, 7):
                r.labels[(t, n, slot)] = row if t > 2 or n == r.source(slot) else {"label": "ignores"}
    return runs


def test_source_checks_and_round_6_is_the_real_test(every_round, tmp_path, monkeypatch):
    data = {"G1": [], "G2": []}
    for r in every_round:
        data["G1" if r.start["arm"] == "solo" else "G2"].append((SimpleNamespace(arm=r.start["arm"]), r))
    real = detector_eval.evaluate(FACTS, every_round, synthetic.fixed_salt(tmp_path), n_shuffles=0)
    monkeypatch.setattr("outbreak.evidence.write_json", lambda *_: pytest.fail("evidence was written"))
    out = x.source_checks(data, FACTS)
    want = {e["metric"]: e for e in real["entries"] if (e["dataset"], e["split"]) == ("detector solo", "all")}
    for t in ("3", "6"):                                     # rounds 3 to 6 are the same here
        for mine, theirs in (("detector", "accuracy: detector"), ("random_carrier", "accuracy: random_carrier"),
                             ("detector_minus_random_carrier", "detector minus random_carrier")):
            for k in ("value", "ci_low", "ci_high", "n"):
                assert out["by_round"][t][mine][k] == pytest.approx(want[theirs][k])
    assert out["by_round"]["2"]["detector"]["value"] == out["by_round"]["2"]["random_carrier"]["value"] == 1
    assert out["whole_log"]["first_carrier_with_order"]["value"] == 1
    # the source carries in all 6 rounds, everybody else in at most 4
    assert out["whole_log"]["most_carrying_messages_no_order"]["value"] == 1
    assert out["seed_carries_by_round"] == {str(t): 1 for t in range(1, 7)}
    assert out["seed_carries_next_round"] == {"if_it_carried": 1, "if_it_did_not": None}
    last = out["last_round_sentences"]
    assert last["with_an_agent_or_told"] > last["of_these_where_nobody_carries"] == 0     # here the source always does
    # no sentence about the statement in round 2, so the five features read from such sentences are 0
    assert out["features_always_zero"]["2"] == ["hedged", "attributes", "named_as_source", "slot_share", "slot_first"]
    assert out["features_always_zero"]["6"] == []
    json.dumps(out, allow_nan=False)


def test_parts_without_runs_are_left_out():
    assert x.defence_checks({}, FACTS) == {"exploratory": True}
    assert x.source_checks({}, FACTS) is None
    out = x.defence_checks(blocks(false=make("false", BASE), quarantine=make("quarantine", BASE, held=HELD)), FACTS)
    assert set(out) == {"exploratory", "quarantine"}
    silent = x.defence_checks(blocks(false=make("false", BASE), checker=make("checker"),
                                     source_rule=make("source_rule"), placebo_checker=make("placebo_checker")), FACTS)
    assert silent["filler_cost"]["corrected_fillers"] == {"compared": 0}
    assert silent["checker"]["runs_without_claim_note"] == 1
    json.dumps([out, silent], allow_nan=False)
