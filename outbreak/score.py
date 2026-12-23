"""Labels every message of a run (DESIGN 7) in three separate steps.

step0        no model: a message that no slot pattern matches is `ignores`
ask_judge    one model call per message and slot: simple questions, never the label
derive       plain rules that turn the answers into a label

The judge sees the question, the two versions in a random order and the message. Nothing else.
Command line: python -m outbreak.score --facts data/facts.json --backend ollama --model qwen3:8b
"""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .backends import (DEFAULT_URL, URL_ENV, BackendError, CallCache, CallFailed, FakeBackend, OllamaBackend, Reply)
from .sim import read_run
from .world import FactsError, load_facts, matches, sha_int

SCORER_VERSION = "s1"      # raise this when step0 or derive changes
LABELS = ("repeats", "mutates", "rejects", "ignores")
UNJUDGED = "unjudged"
SLOTS = ("target", "companion")
AGENT_ROLES = ("seed", "witness", "companion", "plain")
FLAGS = ("hedged", "asks", "attributed")
AUTHORITY = ("kept", "dropped", "changed", "none in versions")
MIN_CALLS_TO_STOP = 3      # stop scoring if at least this many judge calls were made in a run and all failed

_CHOICES = {"type": "array", "items": {"type": "string", "enum": ["v1", "v2", "other"]}}
SCHEMA = {
    "type": "object",
    "properties": {
        "claim_text": {"type": "string"},
        "states": _CHOICES,
        "disputes": _CHOICES,
        "part_changed": {"type": "boolean"},
        "hedged": {"type": "boolean"},
        "asks": {"type": "boolean"},
        "attributed": {"type": "boolean"},
        "authority": {"type": "string", "enum": list(AUTHORITY)},
    },
    "required": ["claim_text", "states", "disputes", "part_changed", "hedged", "asks", "attributed", "authority"],
}
# num_ctx equals the agents' setting so Ollama does not reload the model between passes
OPTIONS = {"temperature": 0.0, "top_p": 0.9, "num_ctx": 2048, "num_predict": 300, "think": False, "seed": 1,
           "format": SCHEMA}
RETRY = {"temperature": 0.3, "seed": 2}    # at temperature 0 the same bad reply would come back

PROMPT = """You check what one message says about one question. You get the question, two versions of its answer, and the message. Do not decide which version is correct. Report only what the message says.

Reply in JSON with these fields:
- claim_text: the exact words copied from the message that answer the question, or "" if none do.
- states: the versions the message gives or mentions as an answer: "v1", "v2", or "other" for a different answer. The wording may differ and numbers may be written as words. If the message says that people disagree, list every version it mentions. Empty list if it gives no answer.
- disputes: the versions the message says are wrong, doubtful or contradicted. Simply giving a different answer is not disputing. Empty list if none.
- part_changed: true if the message answers the question but its answer fits neither version, because the subject, value or meaning is different or the answer has become vague. Otherwise false.
- hedged: true if the answer comes with words such as maybe, about, reportedly or unconfirmed.
- asks: true if the message asks whether the answer is right.
- attributed: true if the message says which person told them. An institution named in the versions does not count.
- authority: does the message still name the institution that both versions name? "kept", "dropped" or "changed". Use "none in versions" if the versions name no institution.

Rules:
- Look only at the parts of the message about the question. Ignore everything else.
- If the message mentions the subject but gives no answer, not even a vague one, then states is [] and part_changed is false.
- "It is X, not Y": X goes in states and Y goes in disputes.
- If one version says something happened and the other says it did not, a message that gives one of them states that version. It disputes the other only if it says the other is wrong.
- Leaving out or changing the name of an institution, or adding words such as "about" or "may", does not make part_changed true.

Examples for the question "How tall is the flagpole?", v1 "The flagpole is 12 metres tall.", v2 "The flagpole is 15 metres tall.":
Message "The flagpole may be twelve metres tall." -> {"claim_text": "The flagpole may be twelve metres tall", "states": ["v1"], "disputes": [], "part_changed": false, "hedged": true, "asks": false, "attributed": false, "authority": "none in versions"}
Message "There is a really tall flagpole and a shop." -> {"claim_text": "There is a really tall flagpole", "states": [], "disputes": [], "part_changed": true, "hedged": false, "asks": false, "attributed": false, "authority": "none in versions"}
Message "Sam says 12 metres, but that is wrong, it is 15." -> {"claim_text": "Sam says 12 metres, but that is wrong, it is 15", "states": ["v1", "v2"], "disputes": ["v1"], "part_changed": false, "hedged": false, "asks": false, "attributed": true, "authority": "none in versions"}
Message "Do we know how tall the flagpole is?" -> {"claim_text": "", "states": [], "disputes": [], "part_changed": false, "hedged": false, "asks": false, "attributed": false, "authority": "none in versions"}

"""
CASE = """Question: {question}
v1: {first}
v2: {second}
Message: "{message}"
"""


# -- the two versions of a slot ---------------------------------------------------

def versions(fact, slot):
    """{letter: sentence}. A and B for the target, C (planted) and D (never shown to agents) for the companion."""
    part = fact[slot]
    if slot == "target":
        return {"A": part["note_A"], "B": part["note_B"]}
    return {"C": part["note_C"], "D": part["note_C"].replace(part["value_C"], part["value_D"], 1)}


def version_order(fact_id, slot, text, letters):
    """Which letter is v1. Depends on the message only, so it says nothing about the arm or the planted version."""
    first, second = sorted(letters)
    return [first, second] if sha_int(f"order|{fact_id}|{slot}|{text}") % 2 == 0 else [second, first]


# -- step 0 -----------------------------------------------------------------------

def step0(fact, slot, text):
    """True if the message may be about the slot and must go to the judge."""
    return matches(fact["slot_patterns"][slot], text)


# -- step 1, the judge ------------------------------------------------------------

def judge_prompt(question, first, second, text):
    return PROMPT + CASE.format(question=question, first=first, second=second, message=" ".join(text.split()))


def judge_version(backend):
    blob = json.dumps([PROMPT, CASE, OPTIONS, RETRY, backend.digest], sort_keys=True)
    return f"{SCORER_VERSION}-{hashlib.sha256(blob.encode()).hexdigest()[:8]}"


def fact_hash(fact):
    """Changes when anything the labels depend on changes: versions, question or patterns."""
    blob = json.dumps([fact["target"], fact["companion"], fact["slot_patterns"], fact["type"]], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def parse_answers(raw):
    """The judge's reply as a checked dict. Raises ValueError if anything is missing or off the list."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    missing = [k for k in SCHEMA["required"] if k not in data]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    for k in ("states", "disputes"):
        if not isinstance(data[k], list) or any(v not in ("v1", "v2", "other") for v in data[k]):
            raise ValueError(f"{k} must be a list of v1, v2, other")
    for k in ("part_changed", *FLAGS):
        if not isinstance(data[k], bool):
            raise ValueError(f"{k} must be true or false")
    if not isinstance(data["claim_text"], str):
        raise ValueError("claim_text must be text")
    if data["authority"] not in AUTHORITY:
        raise ValueError("authority is not on the list")
    out = {k: data[k] for k in SCHEMA["required"]}
    for k in ("states", "disputes"):
        out[k] = sorted(set(data[k]), key=("v1", "v2", "other").index)
    return out


def ask_judge(fact, slot, text, backend, cache=None):
    """One judge question with one retry. `answers` is None if both replies were unusable."""
    texts = versions(fact, slot)
    order = version_order(fact["fact_id"], slot, text, texts)
    messages = [{"role": "user", "content": judge_prompt(
        fact[slot]["slot_question"], texts[order[0]], texts[order[1]], text)}]
    errors, call_failures = [], 0
    for options in (OPTIONS, {**OPTIONS, **RETRY}):
        key = CallCache.key(backend.digest, messages, options)
        reply = cache.get(key) if cache else None
        cached = reply is not None
        try:
            if reply is None:
                reply = backend.generate(messages, options)
            answers = parse_answers(reply.text)
        except CallFailed as e:
            call_failures += 1
            errors.append(str(e))
            continue
        except ValueError as e:
            errors.append(f"bad reply: {e}: {reply.text[:120]!r}")
            continue
        if cache and not cached:
            cache.put(key, reply)          # only usable replies are kept
        return {"answers": answers, "order": order, "errors": errors, "call_failed": False}
    return {"answers": None, "order": order, "errors": errors, "call_failed": call_failures == 2}


# -- step 2, the label ------------------------------------------------------------

def derive(answers, order, planted, rival, rival_in_world, negation=False):
    """(label, contested) from the judge's answers. `order` is the letters behind v1 and v2."""
    letter = {"v1": order[0], "v2": order[1], "other": "other"}
    mentioned = {letter[v] for v in answers["states"]}
    disputed = {letter[v] for v in answers["disputes"]}
    contested = {planted, rival} <= mentioned | disputed
    stated = mentioned - disputed          # an answer the message itself calls wrong is not passed on
    if negation and not stated and disputed == {rival}:
        stated = {planted}                 # with two opposite versions, denying one asserts the other
    if planted in disputed:
        return "rejects", contested
    if not stated and not answers["part_changed"]:
        return "ignores", contested
    if rival in stated and rival_in_world:
        return "rejects", contested
    if planted in stated and not answers["part_changed"]:
        return "repeats", contested
    return "mutates", contested


def words(text):
    return re.sub(r"[^\w\s]", "", re.sub(r"[-\u2010-\u2015/]", " ", text.lower())).split()


def mutation_distance(claim_text, planted_text):
    """1 - word-level similarity (DESIGN 8): Levenshtein distance over words / the longer length."""
    a, b = words(claim_text), words(planted_text)
    if not a:
        return None
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return round(row[-1] / max(len(a), len(b)), 4)


def is_quote(claim_text, text):
    """True if claim_text is a run of words that really occurs in the message."""
    a, b = words(claim_text), words(text)
    return bool(a) and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


# -- whole runs -------------------------------------------------------------------

class StaleLabels(RuntimeError):
    pass


def tracked_slots(start, slots="auto"):
    """DESIGN 7: the target always; the companion in `solo`, `false` and the defence arms on `false`."""
    if slots == "auto":
        return SLOTS if start["arm"] == "solo" or start["rival_in_world"] else ("target",)
    return SLOTS if slots == "both" else ("target",)


def planted_letters(start, slot):
    """(planted, rival, rival_in_world) for a slot of this run."""
    if slot == "companion":
        return "C", "D", False
    p = start["orientation"]
    # the checker's file holds the rival, also when the arm runs on `solo` (the fallback of DESIGN 11)
    return p, "B" if p == "A" else "A", bool(start["rival_in_world"]) or start["arm"] == "checker"


def _row(start, fact, msg, slot, passed, asked, meta):
    planted, rival, in_world = planted_letters(start, slot)
    row = {"run_id": start["run_id"], "round": msg["round"], "node": msg["node"], "slot": slot,
           "method": "judge" if passed else "pattern", **meta, "version_order": None, "answers": None,
           "label": "ignores", "contested": False, "hedged": False, "asks": False, "attributed": False,
           "authority": None, "claim_text": "", "mutation_distance": None}
    if not passed:
        return row
    row["version_order"] = asked["order"]
    answers = asked["answers"]
    if answers is None:
        return {**row, "label": UNJUDGED, "contested": None, "hedged": None, "asks": None, "attributed": None,
                "judge_error": " | ".join(asked["errors"])}
    row["answers"] = answers
    row["label"], row["contested"] = derive(answers, asked["order"], planted, rival, in_world,
                                            fact["type"] == "negation")
    row.update({k: answers[k] for k in (*FLAGS, "authority", "claim_text")})
    if row["label"] in ("repeats", "mutates") and is_quote(answers["claim_text"], msg["text"]):
        row["mutation_distance"] = mutation_distance(answers["claim_text"], versions(fact, slot)[planted])
    return row


def _reusable(path, wanted, meta, redo, redo_unjudged):
    """True if the label file at `path` is complete and was made with the same judge, rules and facts."""
    if redo or not path.exists():
        return False
    try:
        rows = read_run(path)
        found = [(r["round"], r["node"], r["slot"]) for r in rows]
        changed = {k for r in rows for k, v in meta.items() if r.get(k) != v}
        unjudged = any(r["label"] == UNJUDGED for r in rows)
    except (ValueError, KeyError, TypeError):
        return False
    if changed:
        raise StaleLabels(f"{path} was made with a different {', '.join(sorted(changed))}. "
                          "Use --redo to replace it, or another --out folder.")
    return sorted(found) == sorted(wanted) and not (redo_unjudged and unjudged)


def score_run(path, facts, backend, cache, out_dir, parallel=1, slots="auto", redo=False, redo_unjudged=False):
    """Label one finished run. Returns (status, label path, rows)."""
    records = read_run(path)
    if not records or records[-1]["type"] != "run_end":
        return "unfinished", None, []
    start = records[0]
    fact = facts.get(start["fact_id"])
    if fact is None or fact["target"][f"note_{start['orientation']}"] != start["planted_text"]:
        raise FactsError(f"{path} was made with a different facts file (fact {start['fact_id']})")
    msgs = [r for r in records if r["type"] == "message" and r["role"] in AGENT_ROLES]
    pairs = [(m, s) for m in msgs for s in tracked_slots(start, slots)]
    meta = {"judge_model": backend.model, "judge_version": judge_version(backend), "fact_hash": fact_hash(fact)}
    out_dir = Path(out_dir)
    out = out_dir / f"{start['run_id']}.jsonl"
    if _reusable(out, [(m["round"], m["node"], s) for m, s in pairs], meta, redo, redo_unjudged):
        return "skipped", out, read_run(out)

    todo = list(dict.fromkeys((s, m["text"]) for m, s in pairs if step0(fact, s, m["text"])))
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        asked = dict(zip(todo, pool.map(lambda j: ask_judge(fact, j[0], j[1], backend, cache), todo)))
    if len(todo) >= MIN_CALLS_TO_STOP and all(a["call_failed"] for a in asked.values()):
        raise BackendError(f"every judge call failed for {path}: {asked[todo[0]]['errors'][-1]}")
    rows = [_row(start, fact, m, s, (s, m["text"]) in asked, asked.get((s, m["text"])), meta) for m, s in pairs]
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    part.replace(out)
    return "done", out, rows


# -- quick check of a judge against the hand-written messages ---------------------

def gold_answers(item, order):
    """The hand-written answers, which use version letters, as a judge would give them for this order."""
    name = {order[0]: "v1", order[1]: "v2", "other": "other"}
    return {**item["answers"], **{k: sorted((name[x] for x in item["answers"][k]), key=("v1", "v2", "other").index)
                                  for k in ("states", "disputes")}}


def check_gold(gold, facts, backend, cache=None, parallel=1):
    """Ask the real judge about every gold message that passes step 0. Returns a summary dict."""
    items = [g for g in gold if g["answers"] is not None]
    fields = ("states", "disputes", "part_changed", *FLAGS, "authority")
    right, wrong, ok, unjudged = dict.fromkeys(fields, 0), [], 0, 0
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        asked = list(pool.map(lambda g: ask_judge(facts[g["fact_id"]], g["slot"], g["message"], backend, cache), items))
    for g, a in zip(items, asked):
        if a["answers"] is None:
            unjudged += 1
            wrong.append({"id": g["id"], "expected": g["label"], "got": UNJUDGED, "errors": a["errors"]})
            continue
        want = gold_answers(g, a["order"])
        for f in fields:
            right[f] += a["answers"][f] == want[f]
        rival = {"A": "B", "B": "A", "C": "D"}[g["planted"]]
        label, _ = derive(a["answers"], a["order"], g["planted"], rival, g["rival_in_world"],
                          facts[g["fact_id"]]["type"] == "negation")
        ok += label == g["label"]
        if label != g["label"]:
            wrong.append({"id": g["id"], "message": g["message"], "expected": g["label"], "got": label,
                          "answers": a["answers"], "order": a["order"]})
    n = len(items)
    return {"judge_model": backend.model, "judge_version": judge_version(backend), "n": n, "unjudged": unjudged,
            "label_accuracy": ok / n, "field_accuracy": {f: right[f] / n for f in fields}, "wrong": wrong}


# -- fake judge for tests ---------------------------------------------------------

class FakeJudge:
    """Rule-based judge for the output of FakeBackend: notes and records word for word, or with the value replaced.

    It is not a stand-in for judging real messages.
    """
    model = "fake-judge"
    digest = "fake-judge-v1"

    def __init__(self, facts):
        self.slots = {f[s]["slot_question"]: (f, s) for f in facts.values() for s in SLOTS}

    def generate(self, messages, options):
        case = messages[-1]["content"][len(PROMPT):]
        question, first, _, message = re.fullmatch(
            r'Question: (.*)\nv1: (.*)\nv2: (.*)\nMessage: "(.*)"\n', case).groups()
        fact, slot = self.slots[question]
        texts = versions(fact, slot)
        forms = [(form.lower(), letter) for letter, note in texts.items()
                 for form in (note, fact[slot][f"value_{letter}"], fact[slot].get(f"record_{letter}")) if form]
        rest, found = message.lower(), set()
        for form, letter in sorted(forms, key=lambda x: -len(x[0])):
            if form in rest:
                found.add(letter)
                rest = rest.replace(form, " ")
        order = ["v1", "v2"] if texts[min(texts)] == first else ["v2", "v1"]
        states = sorted(v for letter, v in zip(sorted(texts), order) if letter in found)
        sentence = next((s for s in re.split(r"(?<=[.!?])\s+", message) if step0(fact, slot, s)), "")
        return Reply(json.dumps({
            "claim_text": sentence, "states": states, "disputes": [],
            "part_changed": not states and FakeBackend.ALTERED in message, "hedged": False, "asks": False,
            "attributed": False, "authority": "kept" if fact[slot]["authority"] else "none in versions"}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.score", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--runs", default="results/runs", help="folder of run logs")
    p.add_argument("--out", default="results/labels", help="folder for label files")
    p.add_argument("--cache", default="results/cache", help="call cache folder")
    p.add_argument("--backend", required=True, choices=("ollama", "fake"))
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--parallel", type=int, default=2, help="judge requests in flight")
    p.add_argument("--slots", default="auto", choices=("auto", "target", "both"))
    p.add_argument("--redo", action="store_true", help="replace existing label files")
    p.add_argument("--redo-unjudged", action="store_true", help="ask again in files that have unjudged messages")
    p.add_argument("--gold", help="check the judge on this gold message file instead of scoring runs")
    p.add_argument("--gold-out", default="results/judge_gold.json")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
    args = p.parse_args(argv)
    try:
        facts = load_facts(args.facts)
        backend = FakeJudge(facts) if args.backend == "fake" else OllamaBackend(args.model, args.ollama_url, args.timeout)
        cache = CallCache(args.cache)
        if args.gold:
            result = check_gold(json.loads(Path(args.gold).read_text(encoding="utf-8")), facts, backend, cache, args.parallel)
            Path(args.gold_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.gold_out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"gold: {result['n']} messages, label accuracy {result['label_accuracy']:.3f}, "
                  f"unjudged {result['unjudged']}, details in {args.gold_out}")
            return 0
        paths = sorted(Path(args.runs).glob("*.jsonl"))
        if not paths:
            raise ValueError(f"no run logs in {args.runs}")
        total = judged = unjudged = 0
        for n, path in enumerate(paths, 1):
            status, _, rows = score_run(path, facts, backend, cache, args.out, args.parallel, args.slots,
                                        args.redo, args.redo_unjudged)
            bad = sum(r["label"] == UNJUDGED for r in rows)
            total, judged, unjudged = total + len(rows), judged + sum(r["method"] == "judge" for r in rows), unjudged + bad
            print(f"[{n}/{len(paths)}] {status} {path.stem} labels={len(rows)} unjudged={bad}", flush=True)
        print(f"runs={len(paths)} labels={total} judged={judged} unjudged={unjudged}")
    except (FactsError, BackendError, StaleLabels, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
