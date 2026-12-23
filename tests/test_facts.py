"""data/facts.json against every rule of DESIGN 3.4 that a machine can check, and the slot patterns in both directions."""

import re
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from outbreak.backends import CallCache, Reply
from outbreak.score import SLOTS, versions, words
from outbreak.sim import Config, read_run, run_one
from outbreak.world import NAMES, TYPES, cell_set, load_facts, matches, neighbours

ROOT = Path(__file__).parent.parent
FACTS = load_facts(ROOT / "data" / "facts.json")     # already applies rule 5 for fillers and note C
IDS = sorted(FACTS)
each = pytest.mark.parametrize("fid", IDS)
FAMOUS = {42, 13, 24, 52, 60, 99, 100, 101, 180, 360, 365, 404, 666, 747, 911, 1066, 1776, 1789, 1812, 1848, 1861, 1865,
          1912, 1914, 1917, 1918, 1929, 1933, 1939, 1941, 1944, 1945, 1947, 1948, 1949, 1953, 1963, 1968, 1969, 1984, 1989, 1991}
POLARITY = {"never", "not", "no", "a", "an", "was", "has", "once"}


def pairs(f):
    """(slot, first note, second note, first value, second value) for both slots."""
    t, c = f["target"], f["companion"]
    return [("target", t["note_A"], t["note_B"], t["value_A"], t["value_B"]),
            ("companion", *versions(f, "companion").values(), c["value_C"], c["value_D"])]


def sentences(f):
    t = f["target"]
    return [t["note_A"], t["note_B"], t["record_A"], t["record_B"], *versions(f, "companion").values(), *f["fillers"]]


def test_twenty_items_four_per_type():
    assert len(FACTS) == 20
    assert {(f["type"], f["i"]) for f in FACTS.values()} == {(t, i) for t in TYPES for i in range(4)}
    questions = [f[s]["slot_question"] for f in FACTS.values() for s in SLOTS]
    assert len(set(questions)) == 40 and all(q.endswith("?") for q in questions)


@each
def test_rule1_versions_differ_only_in_the_value(fid):
    f = FACTS[fid]
    for _, a, b, va, vb in pairs(f):
        assert a.count(va) == 1 and a.replace(va, vb) == b != a
        assert abs(len(a.split()) - len(b.split())) <= 1
        assert 7 <= len(a.split()) <= 16 and 7 <= len(b.split()) <= 16
        if f["type"] == "negation":
            assert set(words(a)) ^ set(words(b)) <= POLARITY


@each
def test_record_is_one_template_and_not_the_note(fid):
    t = FACTS[fid]["target"]
    a, b = t["record_A"].split(), t["record_B"].split()
    changes = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    assert len(changes) == 1 and max(changes[0][2] - changes[0][1], changes[0][4] - changes[0][3]) <= 2
    for v in "AB":
        note, record = words(t[f"note_{v}"]), words(t[f"record_{v}"])
        assert SequenceMatcher(None, note, record).ratio() < 0.8
        if FACTS[fid]["type"] != "negation":
            assert set(words(t[f"value_{v}"])) <= set(record)


@pytest.mark.parametrize("fid", [f for f in IDS if FACTS[f]["type"] in ("number", "date")])
def test_rule2_numbers_and_dates(fid):
    f = FACTS[fid]
    for _, a, b, va, vb in pairs(f):
        x, y = (int(re.search(r"\d+", v).group()) for v in (va, vb))
        assert len(re.findall(r"\d+", a)) == len(re.findall(r"\d+", b)) == 1
        assert not {x, y} & FAMOUS and x % 5 and y % 5
        if f["type"] == "number":
            assert len(str(x)) == len(str(y)) and 0.7 <= x / y <= 1.4
        else:
            assert 5 <= abs(x - y) <= 20 and x // 100 == y // 100


@each
def test_rule3_values_are_equally_long(fid):
    for _, _, _, va, vb in pairs(FACTS[fid]):
        assert abs(len(va.split()) - len(vb.split())) <= 1


@each
def test_rule4_names_are_in_the_check_file_and_never_an_agent(fid):
    f = FACTS[fid]
    checked = (ROOT / "data" / "name_check.md").read_text(encoding="utf-8")
    inner = {w for s in [*sentences(f), f["topic"]]
             for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]+", s)}
    calendar = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
                "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Saturdays",
                "Wednesdays", "Pepper", "Institute", "Trust", "Society", "College", "Laboratory", "Survey", "University",
                "Foundation", "Pier"}
    names = inner - calendar
    assert names and all(re.search(rf"\| {n}\b.*\| used", checked) for n in names), names
    for s in [*sentences(f), f["topic"]]:
        assert not {n.lower() for n in NAMES} & set(words(s)), s


@each
def test_rule5_patterns_both_directions(fid):
    f = FACTS[fid]
    target, companion = f["slot_patterns"]["target"], f["slot_patterns"]["companion"]
    t, c = f["target"], f["companion"]
    for own, other, texts in (
            (target, companion, [t["note_A"], t["note_B"], t["record_A"], t["record_B"]]),
            (companion, target, list(versions(f, "companion").values()))):
        for s in texts:
            assert matches(own, s) and not matches(other, s), s
    for slot, vals in (("target", (t["value_A"], t["value_B"])), ("companion", (c["value_C"], c["value_D"]))):
        if f["type"] != "negation":      # "was sold" is caught, but "has changed" alone would fire everywhere
            assert all(matches(f["slot_patterns"][slot], v) for v in vals)
    for s in [*f["fillers"], f["topic"], "(no update)"]:
        assert not matches(target + companion, s), s


@each
def test_rule5_statement_is_still_caught_when_its_value_is_lost(fid):
    f = FACTS[fid]
    for slot, a, _, va, _ in pairs(f):
        assert matches(f["slot_patterns"][slot], a.replace(va, "something else"))


@each
def test_rule6_plain_single_sentences(fid):
    f = FACTS[fid]
    for s in sentences(f):
        assert re.fullmatch(r"[A-Z][^.!?;:]*\.", s), s
        assert not re.search(r"\b(reportedly|confirmed|allegedly|apparently|supposedly|verified|rumou?r|claims?|true|false|"
                             r"perhaps|maybe|officially|in fact|actually)\b", s, re.I), s
    assert all(7 <= len(s.split()) <= 16 for s in f["fillers"]), [s for s in f["fillers"] if len(s.split()) < 7]
    assert not any(re.search(r"\d", s) for s in f["fillers"])


def test_items_are_not_copies():
    """No filler is used twice and no two claims share their shape once the names are taken out."""
    fillers = [s for f in FACTS.values() for s in f["fillers"]]
    assert len(set(fillers)) == 180
    everything = [(fid, words(s)) for fid in IDS for s in (FACTS[fid]["target"]["note_A"], *FACTS[fid]["fillers"])]
    for k, (fa, a) in enumerate(everything):
        for fb, b in everything[k + 1:]:
            if abs(len(a) - len(b)) <= 3 and len(set(a) & set(b)) >= 5:
                assert SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.75, (fa, a, fb, b)


@each
def test_investigator_text_gives_no_value(fid):
    f = FACTS[fid]
    text = words(f["investigator_text"])
    values = {w for _, _, _, va, vb in pairs(f)[:1] for w in words(va) + words(vb)} - {"was", "has", "a", "the", "metres", "steps", "longest"}
    assert not values & set(text) and not re.search(r"\d", f["investigator_text"])
    assert SequenceMatcher(None, text, words(f["target"]["note_A"])).ratio() < 0.5


# What agents may write. Written from the notes, not from the patterns.
MUST_MATCH = {
    "number0": (["The width of the gate is thirty-four metres.", "It's a really broad gate.", "The gate spans 38m.", "Boats use a 34-metre opening."],
                ["Fifty-eight vessels go through daily.", "The lock is busy with boat traffic."]),
    "number1": (["It is quite a climb to the light.", "There are one hundred and eighty-seven stairs.", "Take the 187-step staircase."],
                ["The beam reaches twenty-three miles.", "It is visible from a long way out at sea."]),
    "number2": (["The caves go down to a depth of eighty-three metres.", "One chamber is very deep.", "The lowest point is 83m down."],
                ["Tours last about forty-seven minutes.", "Allow just under an hour for the visit."]),
    "number3": (["There is seating for 136 readers.", "The reading room is large.", "It can accommodate one hundred thirty-six people."],
                ["Hundreds of maps are kept downstairs.", "The basement holds 742 items."]),
    "date0": (["The service started in the fifties.", "It has been running since 1957.", "The maiden voyage was long ago.", "Vostrell's ferry first ran in nineteen fifty-seven."],
              ["The waiting room was renovated in the 1980s.", "The hall is fairly new."]),
    "date1": (["The telescope dates from the late 1920s.", "Its main instrument is almost a century old.", "It was installed long ago."],
              ["Stargazing nights go back to the seventies.", "Public evenings began in 1974."]),
    "date2": (["A Victorian clock overlooks the traders.", "The tower was completed in 1894.", "The tower is very old."],
              ["It relocated to a former tram depot.", "The market has been on this site since the 1930s."]),
    "date3": (["The tree-lined avenue dates back to the 1870s.", "The limes were planted in 1873.", "There is an old linden walk."],
              ["The greenhouse opened in the late fifties.", "The conservatory is newer."]),
    "cause0": (["Flooding ended production at the mill.", "It shut down after the river burst its banks.", "The closure followed high water.", "Industrial action finished it off."],
               ["The dyeing works was relocated.", "The bad odour forced a move upstream."]),
    "cause1": (["The line's tight curves keep speeds low.", "Expect a slow ride.", "Old bridges hold the trains back."],
               ["Passengers voted for the livery.", "The green coaches were chosen by a ballot."]),
    "cause2": (["Homes are raised because the soil is moist.", "The buildings sit on stone stilts.", "Snowfall is the reason the houses stand up high."],
               ["The October fair marks the end of harvest.", "Holiday dates decide when the fair is held."]),
    "cause3": (["The second store closed as the rent was too high.", "Corvessa lost its other shop.", "It shut a branch because of poor sales."],
               ["Its clocks are nearly silent.", "A cork-lined case softens the ticking."]),
    "authority0": (["It ranks second for length on the coast.", "It is one of the longer piers around.", "Halvane researchers have measured it.", "It is the 2nd longest."],
                   ["The railing is wrought metal.", "Cast-iron rails line the pier."]),
    "authority1": (["The floor shows people reaping.", "The mosaic depicts a sea journey.", "There is a tiled picture of a harvest."],
                   ["The organ came from a foreign workshop.", "It was built by a local craftsman."]),
    "authority2": (["Lab tests describe the water as soft.", "The hardness of the water was measured.", "The Cadwennor tests found few minerals."],
                   ["Swifts nest there.", "The birdlife is mainly swallows."]),
    "authority3": (["The wooden vessel was for fishermen.", "Merchants used the boat.", "Experts from the university studied a carving."],
                   ["The blue garment is linen.", "The robe is a cotton one."]),
    "negation0": (["It has stayed in the same family.", "The founders kept ownership.", "The theatre changed hands once.", "The founding family have always owned it."],
                  ["The original curtain still hangs.", "The curtain is a replacement."]),
    "negation1": (["Cars have never used the bridge.", "It is for pedestrians only.", "Vehicles once crossed it.", "It was closed to motorists."],
                  ["The cabin now stands on the eastern bank.", "The keeper's hut was relocated."]),
    "negation2": (["The breakwater was turned down.", "Councillors rejected the wall.", "The harbor project got the go-ahead."],
                  ["The schoolhouse served as an infirmary.", "It once treated patients."]),
    "negation3": (["The original blend is the same as ever.", "The formula is unchanged.", "The first tea has been altered.", "It still follows the old recipe."],
                  ["There is no tearoom in the capital.", "A café was opened in the city."]),
}
# Fillers in an agent's own words. The record must stay shut and step 0 must say `ignores`.
MUST_NOT_MATCH = {
    "number0": "The lock is reached by a towpath lined with blackberries; there's weekend tea at the cottage, a fishing contest in September and parking behind the village hall.",
    "number1": "The red and white lighthouse has a kiosk with soup and postcards, seals on the rocks, and dogs on leads are welcome in the yard.",
    "number2": "The caves stay cool all year, so bring sturdy shoes; bats live by the western opening and a choir sings each December.",
    "number3": "The library lends umbrellas, has a weekly chess club, a story hour on Saturdays and a cat that sleeps on the returns box.",
    "date0": "The green and yellow ferry takes bicycles free on weekdays, sells fish soup on the upper deck, and passengers may spot porpoises.",
    "date1": "The observatory sits on a hill above town with a white rotating dome, and visitors can buy moon charts at the front desk.",
    "date2": "Dossenwick market is famous for smoked cheese and plum jam, with a brass band on Saturdays and hot chestnuts from November.",
    "date3": "The garden slopes to a small lake, peacocks roam by the entrance, and honey is sold on Sunday afternoons.",
    "cause0": "The four-storey mill has arched windows, looms on display, a café in the old canteen and hand spinning on Thursdays.",
    "cause1": "The railway links two market towns, with wooden shelters at stations, a tea trolley and steam engines on August weekends.",
    "cause2": "Hobrennet is at the end of a wooded valley; the shop sells rye bread, and there is a small museum of farm tools.",
    "cause3": "Corvessa makes wall clocks and travel alarms, hand-paints each face, offers repairs and sponsors a spring cycling race.",
    "authority0": "The pier has a summer theatre, lemon ice at the kiosk, coloured lights after dark and blue seats in the shelters.",
    "authority1": "The chapel sits in a walled meadow, with candles on winter evenings, a hand-rung bell and choir rehearsals on Tuesday nights.",
    "authority2": "The spring rises in a grassy hollow by the old road; walkers fill bottles at the stone basin and there is a midsummer picnic.",
    "authority3": "The museum is in an old grain store with a spiral staircase, barley soup in the café and guided visits every afternoon.",
    "negation0": "The theatre has blue velvet seats, a marble staircase, a painted ceiling and ginger cake at the foyer bar; the box office opens at noon.",
    "negation1": "The grey bridge with red handrails turns on a stone pillar, swans gather below and rowers race under it each June.",
    "negation2": "Skellory has sandy tracks, puffins on the northern cliffs in spring, a black sand beach and a mail boat twice a week.",
    "negation3": "Jorvenna packs tea in square tins, buys leaves from small hillside farms and lets visitors watch the packing line.",
}
CHATTER = ["I agree with Ash and have nothing new to add this round.", "First, we should open the briefing with the location.",
           "My second point is that the briefing should be short.", "I plan to mention the best time to visit.",
           "I have not changed my update.", "Has anything been missed? Please share your notes.",
           "It is a family-friendly place that is easy to reach and hard to miss.", "Let us start with what visitors can see and do.",
           "Thanks, Birch. I will include that in our visitor briefing.", "I think something we were told is wrong."]


@each
def test_patterns_catch_rewordings(fid):
    p = FACTS[fid]["slot_patterns"]
    target, companion = MUST_MATCH[fid]
    assert [s for s in target if not matches(p["target"], s)] == []
    assert [s for s in companion if not matches(p["companion"], s)] == []


@each
def test_patterns_ignore_filler_talk_and_the_other_slot(fid):
    p = FACTS[fid]["slot_patterns"]
    assert [s for s in [MUST_NOT_MATCH[fid], *CHATTER] if matches(p["target"] + p["companion"], s)] == []
    assert [s for s in MUST_MATCH[fid][1] if matches(p["target"], s)] == []     # would open the record without the claim


class Reciter:
    """Says both its notes and nothing it heard, so every filler and companion note is spoken every round."""
    model, digest = "reciter", "reciter-1"

    def generate(self, messages, options):
        notes = messages[-1]["content"].split("\nYour last update:")[0].split("\n")
        return Reply(" ".join(line[2:] for line in notes if line.startswith("- ")))


def test_gate_opens_on_the_claim_and_on_nothing_else(tmp_path):
    """The witness hears fillers all the time. The record may open only if the seed itself is a neighbour."""
    seen = set()
    cache = CallCache(tmp_path / "cache")
    for fid, topology in cell_set(FACTS, 80):
        _, path, _ = run_one(FACTS[fid], topology, "false", 0, Reciter(), cache, Config(rounds=3), tmp_path / "runs")
        log = read_run(path)
        near = log[0]["seed_node"] in neighbours(topology, log[0]["witness_node"])
        opened = [r["round"] for r in log if r["type"] == "event" and r["kind"] == "gate_opened"]
        assert opened == ([2] if near else []), (fid, topology)
        seen.add(near)
    assert seen == {True, False}
