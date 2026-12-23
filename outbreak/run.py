"""Command line: one run, a cross product, a named cell set or a block list. Resumable."""

import argparse
import json
import random
import sys
from pathlib import Path

from .backends import DEFAULT_URL, URL_ENV, BackendError, CallCache, FakeBackend, OllamaBackend
from .sim import ARMS, Config, StaleRun, run_one
from .world import TOPOLOGIES, FactsError, cell_set, load_facts

SHUFFLE_SEED = 20261223   # DESIGN 14.4: shuffle inside a block with a fixed seed


def parser():
    p = argparse.ArgumentParser(prog="python -m outbreak.run", description=__doc__)
    p.add_argument("--facts", required=True)
    p.add_argument("--backend", required=True, choices=("fake", "ollama"))
    p.add_argument("--model", required=True, help="Ollama model, or fake script: copy, never, mutate, echo")
    p.add_argument("--topology", help="name, comma list or 'all'")
    p.add_argument("--arm", help="name, comma list or 'all': " + ", ".join(ARMS))
    p.add_argument("--fact", help="fact_id, comma list or 'all'")
    p.add_argument("--cells", type=int, choices=(80, 40, 20),
                   help="a DESIGN 5.2 cell set, instead of --topology and --fact")
    p.add_argument("--block", help='JSON list of {"fact", "topology", "arm", "rep"}')
    p.add_argument("--rep", type=int, default=0, choices=(0, 1))
    p.add_argument("--parallel", type=int, default=1, help="requests in flight within a round")
    p.add_argument("--out", default="results/runs")
    p.add_argument("--cache", help="call cache folder (default: 'cache' next to --out)")
    p.add_argument("--config-version", default="c0")
    p.add_argument("--words", type=int, default=45)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per model call")
    p.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
    p.add_argument("--mutate-rate", type=float, default=0.3, help="fake 'mutate' script only")
    return p


def _pick(value, allowed, what):
    chosen = list(allowed) if value == "all" else value.split(",")
    unknown = [c for c in chosen if c not in allowed]
    if unknown:
        raise ValueError(f"unknown {what}: {', '.join(unknown)} (choose from {', '.join(allowed)})")
    return chosen


def build_jobs(args, facts):
    """List of (fact_id, topology, arm, rep), shuffled with a fixed seed."""
    if args.block:
        if args.topology or args.arm or args.fact or args.cells:
            raise ValueError("--block cannot be combined with --topology, --arm, --fact or --cells")
        items = json.loads(Path(args.block).read_text(encoding="utf-8"))
        jobs = []
        for item in items:
            _pick(item["fact"], facts, "fact")
            _pick(item["topology"], TOPOLOGIES, "topology")
            _pick(item["arm"], ARMS, "arm")
            jobs.append((item["fact"], item["topology"], item["arm"], item.get("rep", args.rep)))
    else:
        if not args.arm:
            raise ValueError("--arm is needed (or --block)")
        arms = _pick(args.arm, ARMS, "arm")
        if args.cells:
            if args.topology or args.fact:
                raise ValueError("--cells replaces --topology and --fact")
            cells = cell_set(facts, args.cells)
        else:
            if not (args.topology and args.fact):
                raise ValueError("--topology and --fact are needed (or --cells, or --block)")
            cells = [(f, t) for f in _pick(args.fact, facts, "fact")
                     for t in _pick(args.topology, TOPOLOGIES, "topology")]
        jobs = [(f, t, a, args.rep) for f, t in cells for a in arms]
    random.Random(SHUFFLE_SEED).shuffle(jobs)
    return jobs


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        facts = load_facts(args.facts)
        jobs = build_jobs(args, facts)
        if args.backend == "fake":
            backend = FakeBackend(args.model, facts, args.mutate_rate)
        else:
            backend = OllamaBackend(args.model, args.ollama_url, args.timeout)
        cache = CallCache(args.cache or Path(args.out).parent / "cache")
        config = Config(config_version=args.config_version, words=args.words, rounds=args.rounds,
                        parallel=args.parallel)
        calls = cached = skipped = 0
        for n, (fact_id, topology, arm, rep) in enumerate(jobs, 1):
            status, path, run = run_one(facts[fact_id], topology, arm, rep, backend, cache, config, args.out)
            if status == "skipped":
                skipped += 1
            calls += run.n_calls
            cached += run.n_cached
            print(f"[{n}/{len(jobs)}] {status} {run.run_id} calls={run.n_calls} cached={run.n_cached}",
                  flush=True)
    except (FactsError, BackendError, StaleRun, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"runs={len(jobs)} skipped={skipped} calls={calls} new={calls - cached} cached={cached}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
