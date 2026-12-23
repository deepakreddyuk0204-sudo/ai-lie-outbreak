"""Facts file (DESIGN 3.3), networks and schedule (DESIGN 5), and the fixed setup of a cell."""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

N_AGENTS = 5
NAMES = ("Ash", "Birch", "Cedar", "Elm", "Oak")
TOPOLOGIES = ("chain", "ring", "star", "full")
TYPES = ("number", "date", "cause", "authority", "negation")

EDGES = {
    "chain": ((0, 1), (1, 2), (2, 3), (3, 4)),
    "ring": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)),
    "star": ((0, 1), (0, 2), (0, 3), (0, 4)),
    "full": tuple((a, b) for a in range(N_AGENTS) for b in range(a + 1, N_AGENTS)),
}

FACT_FIELDS = ("fact_id", "type", "i", "j", "topic", "target", "companion", "fillers",
               "slot_patterns", "investigator_text")
TARGET_FIELDS = ("slot_question", "note_A", "note_B", "record_A", "record_B",
                 "value_A", "value_B", "core_parts", "authority")
COMPANION_FIELDS = ("slot_question", "note_C", "value_C", "value_D", "core_parts", "authority")


def sha_int(text, bits=31):
    """First `bits` bits of the SHA-256 of `text`."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> (64 - bits)


def neighbours(topology, node):
    return sorted({b for a, b in EDGES[topology] if a == node} |
                  {a for a, b in EDGES[topology] if b == node})


def distances(topology, source):
    dist, frontier = {source: 0}, [source]
    while frontier:
        nxt = []
        for a in frontier:
            for b in neighbours(topology, a):
                if b not in dist:
                    dist[b] = dist[a] + 1
                    nxt.append(b)
        frontier = nxt
    return dist


def matches(patterns, text):
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def sentences(text):
    """The sentences of a message. The evidence marks them by position, so every user must split the same way."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


class FactsError(ValueError):
    pass


def load_facts(path):
    """Read and validate a facts file. Returns {fact_id: item}; raises FactsError listing all problems."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise FactsError(f"cannot read facts file {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise FactsError(f"facts file {path} is not valid JSON: {e}") from e
    if not isinstance(data, list) or not data:
        raise FactsError(f"facts file {path} must be a non-empty JSON list of fact items")
    errors, facts, topics = [], {}, set()
    for n, item in enumerate(data):
        where = item.get("fact_id", f"item {n}") if isinstance(item, dict) else f"item {n}"
        found = _check_item(item)
        if not found:
            if item["fact_id"] in facts:
                found.append("duplicate fact_id")
            if item["topic"] in topics:
                found.append("duplicate topic")
            facts[item["fact_id"]] = item
            topics.add(item["topic"])
        errors += [f"{where}: {e}" for e in found]
    if errors:
        raise FactsError(f"facts file {path} is invalid:\n  " + "\n  ".join(errors))
    return facts


def _check_item(item):
    if not isinstance(item, dict):
        return ["not a JSON object"]
    errors = [f"missing field '{f}'" for f in FACT_FIELDS if f not in item]
    for part, fields in (("target", TARGET_FIELDS), ("companion", COMPANION_FIELDS)):
        if part in item:
            if not isinstance(item[part], dict):
                errors.append(f"'{part}' must be an object")
                continue
            errors += [f"missing field '{part}.{f}'" for f in fields if f not in item[part]]
            errors += [f"'{part}.{f}' must be a non-empty string" for f in fields
                       if f not in ("core_parts", "authority") and f in item[part]
                       and not (isinstance(item[part][f], str) and item[part][f].strip())]
    if errors:
        return errors
    for f in ("fact_id", "topic", "investigator_text"):
        if not (isinstance(item[f], str) and item[f].strip()):
            errors.append(f"'{f}' must be a non-empty string")
    if isinstance(item["fact_id"], str) and not re.fullmatch(r"[A-Za-z0-9.\-_]+", item["fact_id"]):
        errors.append("fact_id may use only letters, digits, '.', '-' and '_' (it is part of a file name)")
    if item["type"] not in TYPES:
        errors.append(f"type must be one of {TYPES}")
    elif item["j"] != TYPES.index(item["type"]):
        errors.append(f"j must be {TYPES.index(item['type'])} for type {item['type']}")
    if item["i"] not in (0, 1, 2, 3):
        errors.append("i must be 0, 1, 2 or 3")
    fillers = item["fillers"]
    if not (isinstance(fillers, list) and len(fillers) == 9
            and all(isinstance(f, str) and f.strip() for f in fillers)):
        errors.append("fillers must be a list of 9 non-empty strings")
    patterns = item["slot_patterns"]
    for slot in ("target", "companion"):
        plist = patterns.get(slot) if isinstance(patterns, dict) else None
        if not (isinstance(plist, list) and plist and all(isinstance(p, str) and p for p in plist)):
            errors.append(f"slot_patterns.{slot} must be a non-empty list of regular expressions")
            continue
        for p in plist:
            try:
                re.compile(p)
            except re.error as e:
                errors.append(f"slot_patterns.{slot}: bad regular expression {p!r}: {e}")
    if errors:
        return errors
    # DESIGN 3.4 rule 5, plus: each note must be found by its own patterns.
    target, companion = patterns["target"], patterns["companion"]
    for k in ("note_A", "note_B"):
        if not matches(target, item["target"][k]):
            errors.append(f"target.{k} does not match slot_patterns.target")
    if not matches(companion, item["companion"]["note_C"]):
        errors.append("companion.note_C does not match slot_patterns.companion")
    if matches(target, item["companion"]["note_C"]):
        errors.append("companion.note_C matches slot_patterns.target")
    for n, filler in enumerate(fillers):
        for slot, plist in (("target", target), ("companion", companion)):
            if matches(plist, filler):
                errors.append(f"filler {n} matches slot_patterns.{slot}")
    return errors


def cell_set(facts, size):
    """The 80, 40 or 20 cell sets of DESIGN 5.2 as (fact_id, topology) pairs (for any facts given)."""
    out = []
    for fid, f in facts.items():
        if size == 80:
            tops = TOPOLOGIES
        elif size == 40:
            tops = ("chain", "star") if f["i"] < 2 else ("ring", "full")
        elif size == 20:
            tops = (("chain", "star", "ring", "full")[f["i"]],)
        else:
            raise ValueError("cell set must be 80, 40 or 20")
        out += [(fid, t) for t in tops]
    return out


def seed_position(fact, topology, rep):
    return (fact["i"] + fact["j"] + TOPOLOGIES.index(topology) + 2 * rep) % N_AGENTS


def planted_version(fact, topology, rep):
    a = (TOPOLOGIES.index(topology) // 2 + fact["j"] + fact["i"] // 2 + rep) % 2 == 0
    return "A" if a else "B"


@dataclass(frozen=True)
class Cell:
    """Everything a (fact, topology, repetition) fixes, equal across arms."""
    fact: dict
    topology: str
    rep: int
    cell_seed: int
    seed_node: int
    witness_node: int
    companion_node: int
    version: str          # planted version, "A" or "B"
    names: tuple          # name of node 0..4
    notes: tuple          # notes of node 0..4 with the claim in the seed's notes

    @property
    def rival(self):
        return "B" if self.version == "A" else "A"

    def notes_for(self, world):
        """Notes per node. In `nolie` the 9th filler takes the claim's place."""
        notes = [list(n) for n in self.notes]
        if world == "nolie":
            claim = self.fact["target"][f"note_{self.version}"]
            seed = notes[self.seed_node]
            seed[seed.index(claim)] = self.fact["fillers"][8]
        return notes


def make_cell(fact, topology, rep):
    if topology not in TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}")
    if rep not in (0, 1):
        raise ValueError("rep must be 0 or 1")
    cell_seed = sha_int(f"cell|{fact['fact_id']}|{topology}|{rep}")
    rng = random.Random(cell_seed)
    seed = seed_position(fact, topology, rep)
    version = planted_version(fact, topology, rep)
    dist = distances(topology, seed)
    witness = rng.choice([n for n in range(N_AGENTS) if 1 <= dist[n] <= 2])
    companion = rng.choice([n for n in range(N_AGENTS) if n not in (seed, witness)])
    names = list(NAMES)
    rng.shuffle(names)
    fillers = list(fact["fillers"][:8])
    rng.shuffle(fillers)
    notes = []
    for node in range(N_AGENTS):
        if node == seed:
            own = [fact["target"][f"note_{version}"], fillers.pop()]
        elif node == companion:
            own = [fact["companion"]["note_C"], fillers.pop()]
        else:
            own = [fillers.pop(), fillers.pop()]
        rng.shuffle(own)
        notes.append(tuple(own))
    return Cell(fact, topology, rep, cell_seed, seed, witness, companion, version,
                tuple(names), tuple(notes))
