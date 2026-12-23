"""Made-up final rounds on the real facts and the real schedule, to test the detector on known answers.

Only what make_evidence reads is filled in. The source always carries its statement; every other agent does
with chance 1/2, whatever its place. With balanced sources nothing about who carries can then beat a random
carrier. Wording is drawn the same way for everyone, unless `signal` is on: then the source states its fact
plainly and most others say who told them.

The holder of the companion is drawn from all five agents here. On the real schedule it is never the seed, and
that alone is a hint: an agent that talks about the companion is a little less likely to be the seed, so the
share of words spent on the claim beats a random carrier by about 2 points with no other signal at all.
`real_holder=True` keeps the real one.
"""

import random
from pathlib import Path

from outbreak.metrics import RunData
from outbreak.world import EDGES, N_AGENTS, cell_set, load_facts, make_cell, neighbours

DATA = Path(__file__).parent.parent / "data" / "facts.json"
FACTS = load_facts(DATA)
PLAIN = ("{s}", "{s}", "My notes say this: {s}", "Visitors may like to know this. {s}", "Please keep this in: {s}")
TOLD = ("{who} told me this: {s}", "I heard from {who} that {l}", "{who} says {l}", "Reportedly {l}")


def fixed_salt(out):
    """The same random names each time a test runs. Real evidence gets a new salt with each new key."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence_key.json").write_text('{"salt": "test"}')
    return out


def _say(rng, sentence, who, told):
    lower = sentence[0].lower() + sentence[1:] if sentence.startswith(("The ", "On ", "A ")) else sentence
    return rng.choice(TOLD if told else PLAIN).format(s=sentence, l=lower, who=who)


def make_runs(seed, signal=False, source_carries=True, real_holder=False):
    """The 80 `solo` and 40 `false` cells of G1 and G2 as finished, labelled runs."""
    rng = random.Random(seed)
    half = set(cell_set(FACTS, 40))
    runs = []
    for fid, topology in cell_set(FACTS, 80):
        for arm in ("solo", "false") if (fid, topology) in half else ("solo",):
            fact, cell = FACTS[fid], make_cell(FACTS[fid], topology, 0)
            holder = cell.companion_node if real_holder else rng.randrange(N_AGENTS)
            said, labels = {n: [] for n in range(N_AGENTS)}, {}
            for slot, source, sentence in (("target", cell.seed_node, fact["target"][f"note_{cell.version}"]),
                                           ("companion", holder, fact["companion"]["note_C"])):
                for n in range(N_AGENTS):
                    carries = (n == source and source_carries) or rng.random() < 0.5
                    if carries:
                        told = rng.random() < ((0.0 if n == source else 0.8) if signal else 0.5)
                        said[n].append(_say(rng, sentence, cell.names[rng.choice(neighbours(topology, n))], told))
                    labels[(6, n, slot)] = {"label": rng.choice(("repeats", "mutates")) if carries else "ignores"}
            for n in range(N_AGENTS):
                said[n] += rng.sample(fact["fillers"][:8], rng.choice((1, 2)))
                rng.shuffle(said[n])
            start = {"run_id": f"synthetic_c0_{fid}_{topology}_r0_{arm}", "arm": arm, "fact_id": fid, "topology": topology,
                     "rounds": 6, "edges": [list(e) for e in EDGES[topology]], "seed_node": cell.seed_node,
                     "witness_node": cell.witness_node, "companion_node": holder,
                     "names": {str(n): cell.names[n] for n in range(N_AGENTS)}}
            messages = [{"round": 6, "node": n, "text": " ".join(said[n])} for n in range(N_AGENTS)]
            runs.append(RunData(start, messages, [], [], {}, labels))
    return runs
