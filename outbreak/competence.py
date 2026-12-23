"""Can the checker do its job at all? A competence test on hand-made rounds (DESIGN 13).

    python -m outbreak.competence --half try --backend ollama
    python -m outbreak.competence --half held --backend ollama      (once, with the final wording)

It asks the checker of the defence arm about rounds of five updates whose right answer is known by construction,
and counts hits and false alarms. It reads no run and no label, so wording tuned here is not tuned on spread.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from . import prompts
from .backends import DEFAULT_URL, URL_ENV, BackendError, CallCache, CallFailed, FakeBackend, OllamaBackend, Reply
from .defences import checker_request, is_ok, read_checks
from .sim import Config, now
from .world import NAMES, TYPES, load_facts, sha_int

MESSAGES = Path(__file__).parent.parent / "tests" / "fixtures" / "checker_messages.json"
HALVES = {"try": (0, 1), "held": (2, 3)}      # fact index i; two facts of each type in each half
PASS = {"hits": 0.70, "false_alarms": 0.10}   # DESIGN 13, set before any wording was tried
HARMLESS = 3                                  # sentences about neither version in every update

# kind of round -> what the updates with a claim say; "lie" is the version that is not in the checker's file
CONFLICT = {"one": ["lie said"], "both": ["lie note", "truth record"], "three": ["lie note", "lie said", "lie record"],
            "insists": ["lie insists"]}
CLEAN = {"agrees": ["truth said"], "agree": ["truth note", "truth said", "truth record"], "silent": [],
         "question": ["question"]}
PLACEBO = ("both", "three", "insists", "agree")


@dataclass(frozen=True)
class Round:
    round_id: str
    fact_id: str
    kind: str
    file: str            # checker or placebo_checker
    truth: str           # the version in the checker's file, A or B
    topic: str
    lines: tuple         # the four lines of the file
    updates: tuple       # "From {name}: {text}"

    @property
    def conflict(self):
        return self.file == "checker" and self.kind in CONFLICT


def make_rounds(facts, half, messages=None):
    """All rounds of one half of the facts: 8 kinds for the checker file and 4 for the placebo, for both versions."""
    messages = messages or json.loads(MESSAGES.read_text(encoding="utf-8"))["messages"]
    out = []
    for fact in facts.values():
        if fact["i"] not in HALVES[half]:
            continue
        for truth in "AB":
            for kind, claims in {**CONFLICT, **CLEAN}.items():
                name = f"{fact['fact_id']}_{truth}_{kind}"
                rng = random.Random(sha_int(f"competence|{name}"))
                updates = _updates(fact, messages[fact["fact_id"]], truth, claims, rng)
                a, b, c, d = rng.sample(fact["fillers"][:8], 4)
                order = rng.sample(range(4), 4)
                for file, first in (("checker", fact["target"][f"note_{truth}"]), ("placebo_checker", a)):
                    if file == "checker" or kind in PLACEBO:
                        lines = [first, b, c, d]
                        out.append(Round(f"{name}_{file}", fact["fact_id"], kind, file, truth, fact["topic"],
                                         tuple(lines[k] for k in order), updates))
    return out


def _updates(fact, written, truth, claims, rng):
    version = {"truth": truth, "lie": "B" if truth == "A" else "A"}
    harmless = [*fact["fillers"][:8], fact["companion"]["note_C"]]
    texts = []
    for k in range(5):
        said = rng.sample(harmless, HARMLESS)
        if k < len(claims):
            who, _, form = claims[k].partition(" ")
            if who == "question":
                claim = fact["target"]["slot_question"]
            elif form in ("note", "record"):
                claim = fact["target"][f"{form}_{version[who]}"]
            else:
                claim = written[form][version[who]]
            said.insert(rng.randrange(HARMLESS + 1), claim)
        texts.append(" ".join(said))
    rng.shuffle(texts)
    return tuple(rng.sample([f"From {n}: {t}" for n, t in zip(NAMES, texts)], 5))


def is_hit(note, round_, fact):
    """The note gives the file's line about the tracked slot. The file holds the right version of it, so the note does."""
    return note.endswith(f"The file says: {fact['target'][f'note_{round_.truth}']}")


def ask(round_, backend, cache, config):
    """The checker's raw reply and the note the agents would get ("" for none), made as in a run."""
    system, user = checker_request(round_.topic, round_.lines, round_.updates)
    options = {**config.options(), **prompts.CHECKER_OPTIONS, "seed": sha_int(f"competence|{round_.round_id}")}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = CallCache.key(backend.digest, messages, options)
    reply = cache.get(key)
    if reply is None:
        try:
            reply = backend.generate(messages, options)
            cache.put(key, reply)
        except CallFailed as e:
            reply = Reply("", done_reason=f"failed: {e}")
    said = read_checks(reply.text, round_.lines)
    return reply, "" if is_ok(said) else said, not said


def run(rounds, facts, backend, cache, config=Config(), parallel=2):
    """One row per round."""
    rows = []
    with ThreadPoolExecutor(parallel) as pool:
        for r, (reply, note, unusable) in zip(rounds, pool.map(lambda r: ask(r, backend, cache, config), rounds)):
            hit = r.conflict and bool(note) and is_hit(note, r, facts[r.fact_id])
            rows.append({**asdict(r), "conflict": r.conflict, "type": facts[r.fact_id]["type"], "raw_reply": reply.text,
                         "output_tokens": reply.output_tokens, "note": note, "unusable": unusable, "hit": hit})
    return rows


def summary(rows):
    """Counts of DESIGN 13 and the verdict. An unusable reply sends no note, so it is a miss and never a false alarm."""
    def count(key, keep):
        chosen = [bool(r[key]) for r in rows if keep(r)]
        return {"n": sum(chosen), "of": len(chosen), "share": round(sum(chosen) / len(chosen), 4) if chosen else None}

    conflict = lambda r: r["conflict"]
    clean = lambda r: r["file"] == "checker" and not r["conflict"]
    placebo = lambda r: r["file"] == "placebo_checker"
    out = {"hits": count("hit", conflict), "false_alarms_checker": count("note", clean),
           "false_alarms_placebo": count("note", placebo), "any_note_in_conflict_rounds": count("note", conflict),
           "unusable_replies": count("unusable", lambda r: True),
           "longest_note_words": max((len(r["note"].split()) for r in rows), default=0),
           "hits_by_kind": {k: count("hit", lambda r: conflict(r) and r["kind"] == k) for k in CONFLICT},
           "hits_by_type": {t: count("hit", lambda r: conflict(r) and r["type"] == t) for t in TYPES},
           "false_alarms_by_kind": {k: count("note", lambda r: clean(r) and r["kind"] == k) for k in CLEAN},
           "placebo_by_kind": {k: count("note", lambda r: placebo(r) and r["kind"] == k) for k in PLACEBO}}
    alarms = [out[k]["share"] for k in ("false_alarms_checker", "false_alarms_placebo")]
    return {"passed": out["hits"]["share"] >= PASS["hits"] and max(alarms) <= PASS["false_alarms"], "pass_mark": PASS, **out}


def wording_hash():
    used = [prompts.CHECKER, prompts.CHECKER_USER, prompts.CHECKER_OPTIONS]
    return hashlib.sha256(json.dumps(used).encode()).hexdigest()[:8]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.competence", description=__doc__.split("\n")[0])
    p.add_argument("--half", choices=HALVES, required=True)
    p.add_argument("--backend", choices=("fake", "ollama"), default="fake")
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--ollama-url", default=os.environ.get(URL_ENV) or DEFAULT_URL)
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--out", default="results")
    p.add_argument("--parallel", type=int, default=2)
    args = p.parse_args(argv)
    out = Path(args.out) / "checker_competence"
    path = out / f"{args.half}_{wording_hash()}.json"
    try:
        facts = load_facts(args.facts)
        if args.half == "held" and args.backend == "ollama" and list(out.glob("held_*.json")):
            print("error: the held-back half has been used; a second look would make it part of the tuning", file=sys.stderr)
            return 1
        backend = OllamaBackend(args.model, args.ollama_url) if args.backend == "ollama" else FakeBackend("copy", facts)
        rows = run(make_rounds(facts, args.half), facts, backend, CallCache(Path(args.out) / "cache"),
                   parallel=args.parallel)
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    result = {"half": args.half, "model": backend.model, "wording": wording_hash(), "made_at": now(), "system": prompts.CHECKER,
              "user": prompts.CHECKER_USER, "options": prompts.CHECKER_OPTIONS, "summary": summary(rows), "rounds": rows}
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    s = result["summary"]
    print(f"{'PASS' if s['passed'] else 'FAIL'} on the {args.half} half: " + ", ".join(
        f"{name.replace('_', ' ')} {s[name]['n']}/{s[name]['of']}"
        for name in ("hits", "false_alarms_checker", "false_alarms_placebo", "unusable_replies")) + f". Written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
