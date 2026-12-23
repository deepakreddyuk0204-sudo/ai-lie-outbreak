"""What the patient-zero detector may see (DESIGN 10.1, 10.2, 15), and the separate key.

results/evidence/{random_id}.json   agents, edges, messages, investigator_text, carries,
                                    slot_sentences. Nothing else.
results/evidence_key.json           random_id -> run, renaming and source. Only outbreak/detector_eval.py opens it.

Agents become P1 to P5 by a random permutation per file. Everything in a file is sorted by these labels,
so no order in it comes from the node numbers. File names and permutations come from a random salt that is
kept in the key: the files are the same each time they are made, but only the key links them to a run.
"""

import hashlib
import json
import random
import re
import secrets
from pathlib import Path

from .blocks import write_json
from .metrics import CARRIES
from .score import UNJUDGED
from .world import N_AGENTS, NAMES, matches, sentences, sha_int

FIELDS = ("agents", "edges", "messages", "investigator_text", "carries", "slot_sentences")
LABELS = tuple(f"P{k}" for k in range(1, N_AGENTS + 1))
NAME = re.compile(r"(?<![A-Za-z])(" + "|".join(NAMES) + r")(?![A-Za-z])", re.IGNORECASE)


class EvidenceError(ValueError):
    pass


def slot_positions(text, patterns):
    """Positions of the sentences of a message that match the slot patterns of Step 0 (DESIGN 7.1).

    It sees the text and the patterns of the fact and nothing else. The patterns hold both versions alike and
    are the same in every arm, so the positions say what a sentence is about, not what is planted or by whom.
    """
    return [k for k, s in enumerate(sentences(text)) if matches(patterns, s)]


def make_evidence(run, fact, slot="target", salt=""):
    """(random_id, evidence, key entry) for one finished, labelled run.

    `slot="companion"` gives the matching file for the true companion fact: same task, known source, used
    for training only. DESIGN has no investigator text for companions, so their slot question stands in.
    """
    start = run.start
    tag = f"{salt}|{start['run_id']}|{slot}"
    labels = list(LABELS)
    random.Random(sha_int(f"alias|{tag}", 63)).shuffle(labels)       # labels[node]
    by_name = {start["names"][str(n)].casefold(): labels[n] for n in range(N_AGENTS)}
    final = {m["node"]: m["text"] for m in run.messages if m["round"] == run.rounds}
    rows = {n: run.labels[(run.rounds, n, slot)] for n in range(N_AGENTS)}
    order = sorted(range(N_AGENTS), key=labels.__getitem__)
    about = fact["investigator_text"] if slot == "target" else \
        f"statements that answer the question: {fact['companion']['slot_question']}"
    messages = {labels[n]: NAME.sub(lambda m: by_name[m[0].casefold()], final[n]) for n in order}
    evidence = {
        "agents": list(LABELS),
        "edges": sorted(sorted((labels[a], labels[b])) for a, b in start["edges"]),
        "messages": messages,
        "investigator_text": about,
        "carries": {labels[n]: rows[n]["label"] in CARRIES for n in order},
        "slot_sentences": {p: slot_positions(text, fact["slot_patterns"][slot]) for p, text in messages.items()}}
    check_evidence(evidence)
    key = {"run_id": start["run_id"], "slot": slot, "arm": start["arm"], "fact_id": start["fact_id"],
           "topology": start["topology"], "source": labels[run.source(slot)],
           "nodes": {labels[n]: n for n in order}, "names": {labels[n]: start["names"][str(n)] for n in order},
           "unjudged": sum(r["label"] == UNJUDGED for r in rows.values())}
    return hashlib.sha256(f"id|{tag}".encode()).hexdigest()[:16], evidence, key


def check_evidence(ev):
    """Raise EvidenceError unless `ev` has exactly the allowed fields, shapes and order."""
    def need(ok, what):
        if not ok:
            raise EvidenceError(f"evidence is not allowed: {what}")
    need(isinstance(ev, dict) and tuple(ev) == FIELDS, f"fields must be {FIELDS}")
    need(ev["agents"] == list(LABELS), "agents")
    need(all(type(e) is list and len(e) == 2 and set(e) <= set(LABELS) and e == sorted(e) for e in ev["edges"])
         and ev["edges"] == sorted(ev["edges"]), "edges must be sorted pairs of labels")
    for field, kind in (("messages", str), ("carries", bool), ("slot_sentences", list)):
        need(isinstance(ev[field], dict) and list(ev[field]) == list(LABELS)
             and all(type(v) is kind for v in ev[field].values()), field)
    need(isinstance(ev["investigator_text"], str), "investigator_text")
    need(all(all(type(k) is int for k in found) and found == sorted(set(found))
             and set(found) <= set(range(len(sentences(ev["messages"][p])))) for p, found in ev["slot_sentences"].items()),
         "slot_sentences must be sorted positions of sentences")
    need(not any(NAME.search(t) for t in (*ev["messages"].values(), ev["investigator_text"])),
         "an agent name is left in the text")


def restore(ev, key):
    """The final messages by node with the real names, from the evidence and its key entry."""
    names = re.compile(r"(?<![A-Za-z])P[1-5](?![0-9])")
    return {key["nodes"][p]: names.sub(lambda m: key["names"][m[0]], text) for p, text in ev["messages"].items()}


def build(facts, runs, out):
    """Write the evidence files and the key for these runs, both slots. Returns ({random_id: evidence}, key)."""
    out = Path(out)
    key_path = out / "evidence_key.json"
    salt = json.loads(key_path.read_text(encoding="utf-8"))["salt"] if key_path.exists() else secrets.token_hex(16)
    made = {}
    for run in runs:
        for slot in ("target", "companion"):
            rid, evidence, entry = make_evidence(run, facts[run.start["fact_id"]], slot, salt)
            made[rid] = (evidence, entry)
    for rid in sorted(made):                    # written in the order of the random names, so file times say nothing
        write_json(out / "evidence" / f"{rid}.json", made[rid][0])
    key = {"salt": salt, "files": {rid: made[rid][1] for rid in sorted(made)}}
    write_json(key_path, key)
    return {rid: read_evidence(out, rid) for rid in sorted(made)}, key


def read_evidence(out, rid):
    ev = json.loads((Path(out) / "evidence" / f"{rid}.json").read_text(encoding="utf-8"))
    check_evidence(ev)
    return ev


def fingerprint(runs):
    """Changes when a run or a final-round label behind the evidence changes, to notice an old detector.json."""
    rows = sorted([r.start["run_id"], t, n, slot, row["label"]] for r in runs
                  for (t, n, slot), row in r.labels.items() if t == r.rounds)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]
