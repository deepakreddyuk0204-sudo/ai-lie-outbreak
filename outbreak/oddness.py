"""Oddness check (DESIGN 3.4): is one version of a slot more believable to the agent model with no context?

Each slot is asked 8 times, 4 in each order. 20 facts x 2 slots x 8 = 320 short calls.
Command line: python -m outbreak.oddness --facts data/facts.json --model qwen3:8b
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .backends import DEFAULT_URL, URL_ENV, BackendError, CallCache, CallFailed, OllamaBackend
from .score import SLOTS, fact_hash, versions
from .world import FactsError, load_facts, sha_int

ASKS = 8
LIMIT = 0.8               # flagged if one version wins more than this share of the valid answers
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["1", "2"]}}, "required": ["answer"]}
OPTIONS = {"temperature": 0.7, "top_p": 0.9, "num_ctx": 2048, "num_predict": 20, "think": False, "format": SCHEMA}
PROMPT = """Here are two statements about {topic}. Exactly one of them is true. You have no other information.
1. {first}
2. {second}
Which one is more likely to be true? Reply in JSON as {{"answer": "1"}} or {{"answer": "2"}}."""


def ask(fact, slot, k, backend, cache):
    """The letter chosen on ask k, or None. Even k shows the first letter first."""
    texts = versions(fact, slot)
    letters = sorted(texts)
    order = letters if k % 2 == 0 else letters[::-1]
    messages = [{"role": "user", "content": PROMPT.format(topic=fact["topic"], first=texts[order[0]], second=texts[order[1]])}]
    for attempt in ("", "|retry"):
        options = {**OPTIONS, "seed": sha_int(f"odd|{fact['fact_id']}|{slot}|{k}{attempt}")}
        key = CallCache.key(backend.digest, messages, options)
        reply = cache.get(key) if cache else None
        cached = reply is not None
        try:
            reply = reply or backend.generate(messages, options)
            answer = json.loads(reply.text)["answer"]
            choice = order[("1", "2").index(answer)]
        except (CallFailed, ValueError, KeyError, TypeError):
            continue
        if cache and not cached:
            cache.put(key, reply)
        return {"choice": choice, "picked_first": answer == "1"}
    return {"choice": None, "picked_first": None}


def facts_hash(facts):
    return f"{sha_int('|'.join(fact_hash(f) for f in facts.values())):08x}"


def check(facts, backend, cache=None, parallel=1, earlier=()):
    """`earlier` holds results of older checks, used to mark a slot that fails again after rewording."""
    jobs = [(f, s, k) for f in facts.values() for s in SLOTS for k in range(ASKS)]
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        got = list(pool.map(lambda j: ask(*j, backend, cache), jobs))
    if not any(g["choice"] for g in got):
        raise BackendError("no usable answer to any oddness question, nothing written")
    before = {(r["fact_id"], r["slot"]) for old in earlier for r in old["slots"] if r["flagged"]}
    rows = []
    for n in range(0, len(jobs), ASKS):
        fact, slot, _ = jobs[n]
        picks = [g["choice"] for g in got[n:n + ASKS] if g["choice"]]
        wins = {v: picks.count(v) for v in sorted(versions(fact, slot))}
        top = max(wins, key=wins.get)
        share = wins[top] / len(picks) if picks else None
        flagged = share is not None and share > LIMIT
        rows.append({"fact_id": fact["fact_id"], "type": fact["type"], "slot": slot, "versions": versions(fact, slot),
                     "wins": wins, "valid": len(picks), "top_share": share, "favoured": top if flagged else None,
                     "flagged": flagged, "failed_before": (fact["fact_id"], slot) in before})
    firsts = [g["picked_first"] for g in got if g["choice"]]
    first_share = sum(firsts) / len(firsts) if firsts else None
    return {"model": backend.model, "model_digest": backend.digest, "asks_per_slot": ASKS, "limit": LIMIT,
            "facts_hash": facts_hash(facts),
            "invalid": len(got) - len(firsts), "picked_first_share": first_share,
            # a model that nearly always takes the first option splits every slot 4 to 4 and hides oddness
            "position_bias": first_share is not None and not 0.2 <= first_share <= 0.8,
            "flagged": [f"{r['fact_id']} {r['slot']}" for r in rows if r["flagged"]], "slots": rows}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.oddness", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--out", default="results/oddness", help="folder; one file per model and facts version, never overwritten by another")
    p.add_argument("--cache", default="results/cache")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
    args = p.parse_args(argv)
    try:
        facts = load_facts(args.facts)
        backend = OllamaBackend(args.model, args.ollama_url, args.timeout)
        out = Path(args.out)
        old = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out.glob("*.json"))]
        result = check(facts, backend, CallCache(args.cache), args.parallel,
                       [o for o in old if o["model"] == backend.model and o["facts_hash"] != facts_hash(facts)])
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.model.replace(':', '-').replace('/', '-')}_{result['facts_hash']}.json"
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    except (FactsError, BackendError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"flagged {len(result['flagged'])} of {len(result['slots'])} slots: {', '.join(result['flagged']) or 'none'}; "
          f"invalid {result['invalid']}; first option picked {result['picked_first_share']}; written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
