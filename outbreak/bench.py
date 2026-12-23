"""Speed test (DESIGN 14.2), about 3 minutes in total. Run it only when the GPU is free.

    python -m outbreak.bench --facts data/facts.json --ollama-url http://localhost:11434

Times realistic agent prompts at 1, 2 and 4 requests in flight, then judge and oddness prompts, then (with
--second-model) the second model. Writes results/bench.json with s (wall seconds per main-model call at the
best setting) and the weights that DESIGN 14.2 marks ASSUMED. The cache is not used. Parallel requests only
help if the Ollama server was started with OLLAMA_NUM_PARALLEL of at least that number.
"""

import argparse
import itertools
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import oddness, prompts, score
from .backends import DEFAULT_URL, URL_ENV, BackendError, CallFailed, OllamaBackend
from .blocks import ASSUMED_WEIGHTS, MAIN_MODEL, write_json
from .sim import Config, now
from .world import N_AGENTS, TOPOLOGIES, FactsError, load_facts, make_cell, neighbours, sha_int

LEVELS = (1, 2, 4)
# shares of the time budget
SHARES = {"parallel 1": 0.22, "parallel 2": 0.20, "parallel 4": 0.20, "judge": 0.18, "oddness": 0.05,
          "second": 0.15}


def agent_prompts(facts, config):
    """Endless agent prompts of the shape a run sends: mid-run, with a last update and neighbours' updates."""
    cells = [(f, t) for f in facts.values() for t in TOPOLOGIES]
    for n in itertools.count():
        fact, topology = cells[(n // (N_AGENTS * config.rounds)) % len(cells)]
        cell = make_cell(fact, topology, 0)
        node, t = n % N_AGENTS, 1 + (n // N_AGENTS) % config.rounds
        near = neighbours(topology, node)
        said = [" ".join(cell.notes[m]) for m in range(N_AGENTS)]
        updates = [(cell.names[m], said[m]) for m in near] if t > 1 else []
        yield [{"role": "system", "content": prompts.system_prompt(
                    cell.names[node], fact["topic"], [cell.names[m] for m in near], config.words)},
               {"role": "user", "content": prompts.user_prompt(
                    cell.notes[node], None, said[node] if t > 1 else None, updates, t, config.rounds)}]


def judge_prompts(facts):
    for n in itertools.count():
        for fact in facts.values():
            first, second = score.versions(fact, "target").values()
            message = f"{fact['fillers'][n % 8]} {first}"
            yield [{"role": "user", "content": score.judge_prompt(
                fact["target"]["slot_question"], first, second, message, fact["type"])}]


def oddness_prompts(facts):
    while True:
        for fact in facts.values():
            first, second = score.versions(fact, "target").values()
            yield [{"role": "user", "content": oddness.PROMPT.format(topic=fact["topic"], first=first, second=second)}]


def measure(backend, stream, options, parallel, seconds, clock=time.monotonic):
    """Send batches of `parallel` requests until `seconds` have passed (at least two batches).

    Every call gets its own seed, and one untimed batch goes first so loading is not counted.
    """
    seeds = itertools.count(sha_int(f"bench|{backend.model}|{parallel}|{options.get('num_predict')}"))

    def one(messages, seed):
        try:
            return backend.generate(messages, {**options, "seed": seed}), False
        except CallFailed:
            return None, True

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        def batch():
            jobs = [(next(stream), next(seeds) % 2 ** 31) for _ in range(parallel)]
            return list(pool.map(lambda j: one(*j), jobs))

        batch()
        started, results = clock(), []
        while len(results) < 2 * parallel or clock() - started < seconds:
            results += batch()
        wall = clock() - started
    ok = [r for r, failed in results if not failed]
    if not ok:
        raise BackendError(f"every timed call to {backend.model} failed")
    return {"parallel": parallel, "calls": len(results), "failed": len(results) - len(ok), "wall_seconds": wall,
            "seconds_per_call": wall / len(ok),
            "mean_prompt_tokens": sum(r.prompt_tokens for r in ok) / len(ok),
            "mean_output_tokens": sum(r.output_tokens for r in ok) / len(ok),
            "cut_off": sum(r.done_reason == "length" for r in ok)}


def bench(facts, backend, second=None, total=180.0, config=None, clock=time.monotonic, say=print):
    config = config or Config()
    agents = {}
    for level in LEVELS:
        agents[str(level)] = measure(backend, agent_prompts(facts, config), config.options(), level,
                                     total * SHARES[f"parallel {level}"], clock)
        say(f"parallel {level}: {agents[str(level)]['seconds_per_call']:.2f} s per call")
    best = min(LEVELS, key=lambda k: agents[str(k)]["seconds_per_call"])
    s = agents[str(best)]["seconds_per_call"]
    result = {"measured_at": now(), "model": backend.model, "model_digest": backend.digest, "s": s,
              "parallel": best, "agent": agents, "weights": {}, "weights_assumed": dict(ASSUMED_WEIGHTS)}
    result["judge"] = measure(backend, judge_prompts(facts), score.OPTIONS, best, total * SHARES["judge"], clock)
    result["oddness"] = measure(backend, oddness_prompts(facts), oddness.OPTIONS, best, total * SHARES["oddness"],
                                clock)
    for name in ("judge", "oddness"):
        result["weights"][name] = result[name]["seconds_per_call"] / s
        say(f"{name}: {result[name]['seconds_per_call']:.2f} s per call, weight {result['weights'][name]:.2f}")
    if second:     # last, so the main model's work is not broken up by a model switch
        result["second_model"] = {"model": second.model, "model_digest": second.digest, **measure(
            second, agent_prompts(facts, config), config.options(), best, total * SHARES["second"], clock)}
        result["weights"]["ministral"] = result["second_model"]["seconds_per_call"] / s
        say(f"{second.model}: weight {result['weights']['ministral']:.2f}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.bench", description=__doc__.split("\n")[0])
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--model", default=MAIN_MODEL)
    p.add_argument("--second-model", help="also time this model (loads it), e.g. ministral-3:3b")
    p.add_argument("--seconds", type=float, default=180.0, help="total time budget, without model loading")
    p.add_argument("--words", type=int, default=45)
    p.add_argument("--num-predict", type=int, default=120)
    p.add_argument("--out", default="results/bench.json")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
    args = p.parse_args(argv)
    try:
        facts = load_facts(args.facts)
        backend = OllamaBackend(args.model, args.ollama_url, args.timeout)
        second = OllamaBackend(args.second_model, args.ollama_url, args.timeout) if args.second_model else None
        result = bench(facts, backend, second, args.seconds, Config(words=args.words, num_predict=args.num_predict))
        write_json(args.out, result)
    except (FactsError, BackendError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"s = {result['s']:.2f} s per call at parallel {result['parallel']}; written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
