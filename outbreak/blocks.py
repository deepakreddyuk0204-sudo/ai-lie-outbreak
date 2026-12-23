"""The run lists of DESIGN 6, the cut order of 14.3 and a resumable block runner.

    python -m outbreak.blocks run --backend ollama --block G0              # pilot, before any plan
    python -m outbreak.blocks check --backend ollama                       # reply formats of the defence helpers
    python -m outbreak.blocks plan --speed results/bench.json             # fix the cut level from speed
    python -m outbreak.blocks run --backend ollama --upto G6 --time-limit 25000
    python -m outbreak.blocks score --backend ollama                       # labels, with the right slots

Blocks in run order: G0 G1 G2 G3 G4 G5 G3C G2X G1R G6. G3C is the G3 control arms; G2X (G2 on the other
two topologies) and G1R (repetition 1 of G1) are the additions for a faster machine and stay empty unless
the plan adds them.
"""

import argparse
import importlib
import json
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

from .backends import DEFAULT_URL, URL_ENV, BackendError, CallCache, FakeBackend, OllamaBackend
from .retell import ARM as RETELL_ARM, STEPS, TOPOLOGY as RETELL_TOPOLOGY, run_retell
from .run import SHUFFLE_SEED
from .sim import ARMS, Config, StaleRun, is_complete, make_run_id, read_run, run_one
from .world import N_AGENTS, TYPES, FactsError, cell_set, load_facts

ORDER = ("G0", "G1", "G2", "G3", "G4", "G5", "G3C", "G2X", "G1R", "G6")
DEFENCES = ("checker", "source_rule", "quarantine")
CONTROLS = ("placebo_checker", "random_quarantine")
MAIN_MODEL, SECOND_MODEL = "qwen3:8b", "ministral-3:3b"

# DESIGN 14.2 and 14.3
ASSUMED_WEIGHTS = {"ministral": 0.5, "judge": 0.35, "oddness": 0.2}
JUDGE_SHARE = 0.4                 # share of messages passing Step 0, ASSUMED until the pilot measures it
DETECTOR_CALLS, ODDNESS_CALLS = 120, 320
BUDGET_SECONDS = 27000
MAX_STEP = 6
ADDITIONS = ("G2 on all four topologies", "repetition 1 of G1")      # in the order of 14.3
CUT_NAMES = ("G6 from 20 to 10 facts", "G3 control arms from 20 to 10 cells",
             "G3 defences from 40 to 20 cells", "G4 from 20 to 10 facts", "T from 6 to 5",
             "drop G6 and the G3 control arms")


class BlockError(RuntimeError):
    pass


class Job(NamedTuple):
    block: str
    fact_id: str
    topology: str
    arm: str
    rep: int
    model: str            # "main" or "second"


# -- which facts and cells -----------------------------------------------------

def pilot_facts(facts):
    """DESIGN 13: i = 0 for number and date, 1 for cause and authority, 2 for negation."""
    want = dict(zip(TYPES, (0, 0, 1, 1, 2)))
    return {fid: f for fid, f in facts.items() if f["i"] == want[f["type"]]}


def ten_facts(facts):
    """DESIGN 14.3: keep i = j mod 4 and i = (j+1) mod 4 for each type j."""
    return {fid: f for fid, f in facts.items() if f["i"] in (f["j"] % 4, (f["j"] + 1) % 4)}


# -- run lists -----------------------------------------------------------------

def block_jobs(block, facts, plan=None):
    """The jobs of one block, shuffled with a fixed seed. G0 needs no plan."""
    if block not in ORDER:
        raise BlockError(f"unknown block {block!r}: choose from {', '.join(ORDER)}")
    if block == "G0":
        chosen = pilot_facts(facts)
        jobs = [(f, t, "solo", 0) for f, t in cell_set(chosen, 80)]
        jobs += [(f, t, a, 0) for f, t in cell_set(chosen, 20) for a in ("false", "true", "nolie")]
    else:
        if plan is None:
            raise BlockError(f"{block} needs a plan: run `python -m outbreak.blocks plan` first (DESIGN 14.3)")
        level, ten = plan["level"], ten_facts(facts)
        drop = level >= 6
        if block in ("G1", "G1R"):
            rep = int(block == "G1R")
            jobs = [(f, t, "solo", rep) for f, t in cell_set(facts, 80)]
            if rep and "repetition 1 of G1" not in plan["additions"]:
                jobs = []
        elif block in ("G2", "G2X"):
            cells = cell_set(facts, 40)
            if block == "G2X":
                extra = [c for c in cell_set(facts, 80) if c not in cells]
                cells = extra if "G2 on all four topologies" in plan["additions"] else []
            jobs = [(f, t, a, 0) for f, t in cells for a in ("false", "true")]
        elif block == "G3":
            cells = cell_set(facts, 20 if level >= 3 else 40)
            jobs = [(f, t, a, 0) for f, t in cells for a in DEFENCES]
        elif block == "G3C":
            cells = [] if drop else cell_set(ten if level >= 2 else facts, 20)
            jobs = [(f, t, a, 0) for f, t in cells for a in CONTROLS]
        elif block == "G4":
            jobs = [(f, t, "nolie", 0) for f, t in cell_set(ten if level >= 4 else facts, 20)]
        elif block == "G5":
            jobs = [(f, RETELL_TOPOLOGY, RETELL_ARM, rep) for f in facts for rep in (0, 1)]
        else:  # G6
            cells = [] if drop else cell_set(ten if level >= 1 else facts, 20)
            jobs = [(f, t, a, 0) for f, t in cells for a in ("solo", "false", "true")]
    jobs = [Job(block, *j, "second" if block == "G6" else "main") for j in jobs]
    random.Random(SHUFFLE_SEED).shuffle(jobs)
    return jobs


def job_run_id(job, plan):
    return make_run_id(plan["models"][job.model], plan["config_version"], job.fact_id, job.topology,
                       job.rep, job.arm)


def agent_calls(job, rounds=6):
    """New agent calls of one run (DESIGN 14.1), taking the earlier blocks as already in the cache."""
    r = N_AGENTS * rounds
    if job.arm == RETELL_ARM:
        return STEPS
    return {"solo": r, "false": r - 9, "true": r - 9, "nolie": r - 4, "source_rule": r,
            "checker": r - 5 + rounds - 1, "placebo_checker": r - 5 + rounds - 1,
            "quarantine": r - 10 + 1, "random_quarantine": r - 10}[job.arm]


def judge_calls(job, rounds=6, share=JUDGE_SHARE):
    """Expected judge calls of one run: messages x tracked slots x the share passing Step 0."""
    messages = STEPS if job.arm == RETELL_ARM else N_AGENTS * rounds
    slots = 1 if job.arm in (RETELL_ARM, "true", "nolie") or job.model == "second" else 2
    return share * messages * slots


# -- the plan --------------------------------------------------------------------

def base_plan(level=0, additions=(), s=None, weights=None, judge_share=JUDGE_SHARE, config_version="c0",
              words=45, num_predict=120, parallel=1, models=None, g3_base="false",
              source="given on the command line"):
    """A plan at a given cut step. `make_plan` chooses the step; with no arguments this is the default grid."""
    if g3_base not in ("false", "solo"):
        raise BlockError("g3_base is 'false', or 'solo' for the fallback of DESIGN 11")
    rounds = 5 if level >= 5 else 6
    return {"s": s, "s_source": source, "weights": {**ASSUMED_WEIGHTS, **(weights or {})},
            "weights_measured": sorted(weights or {}), "judge_share": judge_share,
            "judge_share_measured": judge_share != JUDGE_SHARE, "level": level,
            "cuts": list(CUT_NAMES[:level]), "additions": list(additions),
            "not_scheduled": ["private probes on G1 and G2 (no speed threshold or prompt in DESIGN)"],
            "rounds": rounds, "words": words, "num_predict": num_predict,
            "config_version": config_version + ("-t5" if rounds == 5 else ""), "parallel": parallel,
            "models": models or {"main": MAIN_MODEL, "second": SECOND_MODEL}, "g3_base": g3_base}


def block_counts(facts, plan):
    """{block: runs, agent calls, judge calls}. G0 always has 6 rounds."""
    out = {}
    for b in ORDER:
        jobs = block_jobs(b, facts, plan)
        rounds = 6 if b == "G0" else plan["rounds"]
        out[b] = {"runs": len(jobs), "agent_calls": sum(agent_calls(j, rounds) for j in jobs),
                  "judge_calls_expected": round(sum(judge_calls(j, rounds, plan["judge_share"]) for j in jobs))}
    return out


def weighted_calls(facts, plan):
    """The whole plan in main-model agent calls (DESIGN 14.2): time = s x this."""
    blocks, w = block_counts(facts, plan), plan["weights"]
    main = sum(v["agent_calls"] for k, v in blocks.items() if k != "G6")
    judge = sum(v["judge_calls_expected"] for v in blocks.values())
    return (main + w["ministral"] * blocks["G6"]["agent_calls"] + w["judge"] * judge + DETECTOR_CALLS
            + w["oddness"] * ODDNESS_CALLS)


def make_plan(facts, s, **settings):
    """DESIGN 14.3: the first cut step whose estimated time fits the budget, from speed and call counts only.

    The additions for a faster machine are taken one at a time, only on top of step 0 and only while they fit.
    """
    if not s > 0:
        raise BlockError("the measured seconds per call must be above 0")
    share = settings.get("judge_share", JUDGE_SHARE)
    if not 0 <= share <= 1:
        raise BlockError("the judge share is a share of messages, from 0 to 1")

    def fits(plan):
        return s * weighted_calls(facts, plan) <= BUDGET_SECONDS

    for level in range(MAX_STEP + 1):
        plan = base_plan(level, s=s, **settings)
        if fits(plan):
            break
    if plan["level"] == 0:
        for n in range(1, len(ADDITIONS) + 1):
            more = base_plan(0, ADDITIONS[:n], s=s, **settings)
            if not fits(more):
                break
            plan = more
    return plan


def plan_summary(facts, plan):
    """The plan with run and call counts per block and the time estimate that decided it."""
    blocks = block_counts(facts, plan)
    seconds = plan["s"] * weighted_calls(facts, plan)
    fits = seconds <= BUDGET_SECONDS
    out = {**plan, "blocks": blocks, "facts_10": sorted(ten_facts(facts)), "budget_seconds": BUDGET_SECONDS,
           "estimated_seconds": round(seconds), "fits": fits}
    if not fits:
        out["warning"] = (f"DOES NOT FIT: even at cut step {plan['level']} the estimate is {round(seconds)} s, "
                          f"{round(seconds - BUDGET_SECONDS)} s over the budget of {BUDGET_SECONDS} s")
    return out


def check_settings(runs_dir, config_version, words, num_predict):
    """WORDS and num_predict are part of a config_version: refuse to reuse one with other values."""
    version = config_version.removesuffix("-t5")
    for path in sorted(Path(runs_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            start = json.loads(fh.readline())
        if start["config_version"].removesuffix("-t5") != version:
            continue
        had = (start["words_limit"], start["options"]["num_predict"])
        if had != (words, num_predict):
            raise BlockError(f"runs with config_version {version} exist with WORDS {had[0]} and num_predict "
                             f"{had[1]}, not {words} and {num_predict}: use a new --config-version")


def load_plan(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


# -- running ---------------------------------------------------------------------

def load_defences():
    """The scientist registers the defence arms in outbreak/defences.py (ARMS[name] = ("false", Hooks))."""
    try:
        importlib.import_module("outbreak.defences")
    except ModuleNotFoundError as e:
        if e.name != "outbreak.defences":
            raise


def check_arms(jobs):
    missing = sorted({j.arm for j in jobs if j.arm != RETELL_ARM and j.arm not in ARMS})
    if missing:
        raise BlockError(f"G3 needs the defence arms {', '.join(missing)}, which are not registered yet. "
                         "Register them in outbreak.sim.ARMS (outbreak/defences.py), or leave G3 and G3C out "
                         "(--block G0 G1 ..., or --skip G3 G3C).")


def run_jobs(jobs, facts, plan, backend_for, cache, out_dir, time_limit=None, clock=time.monotonic, say=print):
    """Run jobs in order, skipping finished ones. `time_limit` seconds: no new run starts after it.

    Returns {"done", "skipped", "left", "calls", "new_calls", "stopped"}.
    """
    started = clock()
    out_dir = Path(out_dir)
    result = {"done": 0, "skipped": 0, "left": 0, "calls": 0, "new_calls": 0, "stopped": False}

    def rounds(job):
        return 6 if job.block == "G0" else plan["rounds"]

    todo = [j for j in jobs if not is_complete(out_dir / f"{job_run_id(j, plan)}.jsonl")]
    todo_calls = sum(agent_calls(j, rounds(j)) for j in todo)
    planned_done = measured_new = 0
    measured_seconds = 0.0
    for n, job in enumerate(jobs, 1):
        run_id = job_run_id(job, plan)
        finished = is_complete(out_dir / f"{run_id}.jsonl")
        if not finished and time_limit is not None and clock() - started >= time_limit:
            result["stopped"] = True
            result["left"] = sum(not is_complete(out_dir / f"{job_run_id(j, plan)}.jsonl") for j in jobs[n - 1:])
            say(f"time limit of {time_limit:g} s reached: {result['left']} runs left, run again to continue")
            break
        backend = backend_for(job.model)
        if backend.model != plan["models"][job.model]:
            raise BlockError(f"backend model {backend.model} is not the planned {plan['models'][job.model]}")
        config = Config(config_version=plan["config_version"], words=plan["words"], rounds=rounds(job),
                        num_predict=plan["num_predict"], parallel=plan["parallel"])
        before = clock()
        if job.arm == RETELL_ARM:
            status, _, calls, cached = run_retell(facts[job.fact_id], job.rep, backend, cache, config, out_dir)
        else:
            world = hooks = None
            if job.block in ("G3", "G3C") and plan["g3_base"] == "solo":     # DESIGN 11 fallback
                world, hooks = "solo", ARMS[job.arm][1]()
            status, _, run = run_one(facts[job.fact_id], job.topology, job.arm, job.rep, backend, cache,
                                     config, out_dir, world=world, hooks=hooks)
            calls, cached = run.n_calls, run.n_cached
        if status == "skipped":
            result["skipped"] += 1
            left = ""
        else:
            result["done"] += 1
            result["calls"] += calls
            result["new_calls"] += calls - cached
            planned_done += agent_calls(job, rounds(job))
            measured_new += calls - cached
            measured_seconds += clock() - before
            per_call = measured_seconds / measured_new if measured_new else plan["s"]
            left = "" if per_call is None else \
                f" about {(todo_calls - planned_done) * per_call / 60:.1f} min of agent calls left"
        say(f"[{n}/{len(jobs)}] {job.block} {status} {run_id} new={calls - cached if status == 'done' else 0}{left}")
    return result


def share_of_facts(facts, share):
    """The facts for one of several processes working side by side. `share` is "1/2", "2/2" and so on.

    Split by fact, never by run: runs that must share cached calls (the arms of one cell) have the same fact.
    """
    try:
        k, n = map(int, share.split("/"))
    except ValueError:
        k = n = 0
    if not 1 <= k <= n:
        raise BlockError(f"--share must look like 1/2 or 2/2, not {share!r}")
    return set(sorted(facts)[k - 1::n])


def score_all(facts, plan, judge, cache, out, parallel=1, say=print, only=None):
    """Label every finished run: the second model's runs for the target slot only (DESIGN 7).

    `only` is a set of fact ids, None for all.
    """
    from .score import score_run
    paths = sorted((Path(out) / "runs").glob("*.jsonl"))
    if not paths:
        raise BlockError(f"no run logs in {Path(out) / 'runs'}")
    second = plan["models"]["second"]
    for n, path in enumerate(paths, 1):
        records = read_run(path)
        start = records[0]
        if only is not None and start["fact_id"] not in only:
            continue
        slots = "auto"
        if start["model"] == second:
            slots = "target"
        elif start["arm"] in DEFENCES + CONTROLS:          # both slots also under the solo fallback
            slots = "both"
        status, _, rows = score_run(path, facts, judge, cache, Path(out) / "labels", parallel, slots)
        say(f"[{n}/{len(paths)}] {status} {path.stem} labels={len(rows)}")
    return len(paths)


# -- command line ------------------------------------------------------------------

def read_speed(path):
    """(s, weights, parallel) from results/bench.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["s"], data.get("weights", {}), data.get("parallel", 1)


def parser():
    p = argparse.ArgumentParser(prog="python -m outbreak.blocks", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--facts", default="data/facts.json")
    common.add_argument("--out", default="results", help="holds runs/, labels/, cache/ and plan.json")
    common.add_argument("--model", help=f"main model (default {MAIN_MODEL}; fake: the script)")
    common.add_argument("--second-model", help=f"G6 model (default {SECOND_MODEL}; fake: copy)")
    common.add_argument("--config-version", help="default c0; with a plan, the plan's")
    common.add_argument("--words", type=int, help="default 45; with a plan, the plan's")
    common.add_argument("--num-predict", type=int, help="default 120; with a plan, the plan's")

    plan = sub.add_parser("plan", parents=[common], help="choose the cut level from measured speed")
    group = plan.add_mutually_exclusive_group(required=True)
    group.add_argument("--speed", help="results/bench.json")
    group.add_argument("--s", type=float, help="measured seconds per qwen3:8b call")
    plan.add_argument("--judge-share", type=float,
                      help=f"share of messages passing Step 0 in the pilot (default {JUDGE_SHARE}, ASSUMED)")
    plan.add_argument("--parallel", type=int)
    plan.add_argument("--g3-base", default="false", choices=("false", "solo"))
    plan.add_argument("--force", action="store_true", help="replace an existing plan")

    for name in ("run", "score", "check"):
        c = sub.add_parser(name, parents=[common])
        c.add_argument("--backend", required=True, choices=("fake", "ollama"))
        c.add_argument("--ollama-url", help=f"default ${URL_ENV} or {DEFAULT_URL}")
        c.add_argument("--timeout", type=float, default=120.0)
        c.add_argument("--parallel", type=int)
        if name != "check":
            c.add_argument("--share", help="work on part of the facts only, e.g. 1/2 here and 2/2 in a second process")
    run = sub.choices["run"]
    what = run.add_mutually_exclusive_group(required=True)
    what.add_argument("--block", nargs="+", choices=ORDER)
    what.add_argument("--upto", choices=ORDER, help="every block up to and including this one")
    run.add_argument("--skip", nargs="+", choices=ORDER, default=[])
    run.add_argument("--time-limit", type=float, help="seconds; no new run starts after this")
    run.add_argument("--mutate-rate", type=float, default=0.3, help="fake 'mutate' script only")
    return p


def _models(args, plan):
    """Model names for this command. The plan's names win; arguments that disagree are an error."""
    fake = getattr(args, "backend", None) == "fake"
    names = dict(plan["models"]) if plan else {
        "main": "fake-record" if fake else MAIN_MODEL, "second": "fake-copy" if fake else SECOND_MODEL}
    for key, given in (("main", args.model), ("second", args.second_model)):
        if given:
            given = f"fake-{given.removeprefix('fake-')}" if fake else given
            if plan and given != names[key]:
                raise BlockError(f"the plan uses {names[key]} as the {key} model, not {given}")
            names[key] = given
    if names["main"] == names["second"]:
        raise BlockError("the second model must differ from the main model")
    return names


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        facts = load_facts(args.facts)
        out = Path(args.out)
        plan = load_plan(out / "plan.json")
        if args.command == "plan":
            if plan and not args.force:
                raise BlockError(f"{out / 'plan.json'} exists. The cut level is fixed before the grid; "
                                 "use --force only if no grid run has been made.")
            weights, parallel, source = {}, args.parallel, "given on the command line"
            s = args.s
            if args.speed:
                s, weights, best = read_speed(args.speed)
                parallel, source = parallel or best, str(args.speed)
            version, words = args.config_version or "c0", args.words or 45
            num_predict = args.num_predict or 120
            check_settings(out / "runs", version, words, num_predict)
            plan = make_plan(facts, s, weights=weights, config_version=version, words=words,
                             num_predict=num_predict, parallel=parallel or 1, models=_models(args, None),
                             g3_base=args.g3_base, source=source,
                             judge_share=JUDGE_SHARE if args.judge_share is None else args.judge_share)
            summary = plan_summary(facts, plan)
            write_json(out / "plan.json", summary)
            print(f"s={s}: cut step {summary['level']}, cuts {summary['cuts'] or 'none'}, additions "
                  f"{summary['additions'] or 'none'}; estimate {summary['estimated_seconds']} s of "
                  f"{BUDGET_SECONDS}; written to {out / 'plan.json'}")
            if not summary["fits"]:
                print(summary["warning"])
            return 0

        for name in ("config_version", "words", "num_predict"):
            if plan and getattr(args, name) not in (None, plan[name]) and \
                    not (args.command == "run" and args.block == ["G0"]):
                raise BlockError(f"the plan fixes {name} = {plan[name]}")
        models = _models(args, plan)
        if args.command == "run" and args.block == ["G0"]:     # pilot tuning: settings come from the arguments
            plan = None
        settings = plan or base_plan(config_version=args.config_version or "c0", words=args.words or 45,
                                     num_predict=args.num_predict or 120, models=models)
        if args.parallel:
            settings = {**settings, "parallel": args.parallel}
        only = share_of_facts(facts, args.share) if getattr(args, "share", None) else None
        made = {}

        def backend_for(role):
            if role not in made:
                made[role] = FakeBackend(models[role], facts, getattr(args, "mutate_rate", 0.3)) \
                    if args.backend == "fake" else OllamaBackend(models[role], args.ollama_url, args.timeout)
            return made[role]

        cache = CallCache(out / "cache")
        if args.command in ("run", "check"):
            check_settings(out / "runs", settings["config_version"], settings["words"], settings["num_predict"])
        if args.command == "score":
            from .score import FakeJudge
            judge = FakeJudge(facts) if args.backend == "fake" else backend_for("main")
            score_all(facts, settings, judge, cache, out, args.parallel or 2, only=only)
            return 0

        load_defences()
        if args.command == "check":
            from .defence_check import run_check
            run_check(facts, settings, backend_for, cache, out)
            return 0
        blocks = args.block or ORDER[:ORDER.index(args.upto) + 1]
        blocks = [b for b in ORDER if b in blocks and b not in args.skip]
        if args.upto and plan and plan["rounds"] != 6 and "G0" in blocks:
            blocks.remove("G0")          # the pilot ran at T = 6 and is not part of a T = 5 grid
        if plan is None and any(b != "G0" for b in blocks):
            if blocks[0] != "G0":
                block_jobs(blocks[0], facts, None)       # raises: a plan is needed
            raise BlockError("run G0 alone, then make the plan (DESIGN 14.3), then run the other blocks")
        jobs = [j for b in blocks for j in block_jobs(b, facts, plan)]
        if only is not None:
            jobs = [j for j in jobs if j.fact_id in only]
        check_arms(jobs)
        result = run_jobs(jobs, facts, settings, backend_for, cache, out / "runs", args.time_limit)
        print(f"runs={len(jobs)} done={result['done']} skipped={result['skipped']} left={result['left']} "
              f"calls={result['calls']} new={result['new_calls']}")
        return 0
    except (BlockError, FactsError, BackendError, StaleRun, ValueError, KeyError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
