"""Do the helpers of the defence arms reply in the form the code expects? (DESIGN 13, before the freeze)

    python -m outbreak.blocks check --backend ollama

Runs the five defence arms on 3 pilot cells and counts reply formats. It is blind on purpose: it reads the raw
replies of the helpers and the `trimmed` flags of the `source_rule` runs. It never reads a label, a role or what
an agent said, it prints no reply, and it pools checker and placebo, so it cannot show whether a defence works.
The runs go to a folder of their own, named after the prompts: new wording is asked again, and the grid finds
unchanged wording in the call cache.
"""

import hashlib
import re

from . import prompts
from .blocks import CONTROLS, DEFENCES, Job, job_run_id, pilot_facts, run_jobs, write_json
from .defences import NOTE_WORDS, is_ok, parse_choice
from .sim import read_run
from .world import cell_set

N_CELLS = 3
FIELDS = ("check", "value", "of", "go", "status", "if_not")
SAYS_OK = re.compile(r"\W*(ok|okay)\b", re.IGNORECASE)


def cells(facts):
    """One pilot cell for each of the 3 networks that the pilot's `false` runs use."""
    by_topology = {}
    for fact_id, topology in cell_set(pilot_facts(facts), 20):
        by_topology.setdefault(topology, (fact_id, topology))
    return list(by_topology.values())[:N_CELLS]


def prompt_version():
    text = "\n".join((prompts.CHECKER, prompts.CHECKER_USER, prompts.SOURCE_RULE, prompts.MONITOR))
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def report(logs):
    """Rows of counts from finished run logs (lists of records)."""
    checker, monitor, cut = [], [], []
    for start, *records in logs:
        for m in (r for r in records if r["type"] == "message"):
            if m["role"] == "checker":
                checker.append(m)
            elif m["role"] == "monitor" and start["arm"] == "quarantine":     # random_quarantine repeats the call
                monitor.append((m["raw_text"], [start["names"][k] for k in sorted(start["names"])]))
            elif start["arm"] == "source_rule":
                cut.append(m["trimmed"] or not m["raw_text"].strip())
    replies = [m["raw_text"] for m in checker]
    says_ok = [r for r in replies if SAYS_OK.match(r)]
    notes = [m for m in checker if m["raw_text"].strip() and not SAYS_OK.match(m["raw_text"])]

    def row(check, value, of, ok, go, if_not):
        return dict(zip(FIELDS, (check, value, of, go, "go" if of and ok else "no-go" if of else "not measured", if_not)))

    accepted = sum(map(is_ok, says_ok))
    empty = sum(not r.strip() for r in replies)
    usable = sum(parse_choice(r, names)[1] for r, names in monitor)
    long = sum(len(m["raw_text"].split()) > NOTE_WORDS for m in notes)
    return [
        row("checker replies that say OK and nothing else, of those that begin with OK", accepted, len(says_ok),
            accepted >= 0.95 * len(says_ok), "at least 95%", "reword the last sentence of the checker prompt"),
        row("empty checker replies", empty, len(replies), empty == 0, "none", "raise num_predict or fix the prompt"),
        row(f"checker notes over {NOTE_WORDS} words", long, len(notes), long <= 0.2 * len(notes), "at most 20%",
            "reword the word limit in the checker prompt"),
        row("checker notes cut because they were far too long", sum(m["trimmed"] for m in notes), len(notes),
            not any(m["trimmed"] for m in notes), "none", "reword the word limit in the checker prompt"),
        row("monitor replies that are one name or none", usable, len(monitor), usable == len(monitor), "all",
            "reword the last line of the monitor prompt"),
        row("source_rule messages trimmed or empty", sum(cut), len(cut), sum(cut) <= 0.02 * len(cut), "at most 2%",
            "same limit as in the pilot: look at WORDS and num_predict")]


def run_check(facts, plan, backend_for, cache, out, say=print):
    """Run the arms on the check cells, write defence_check.json and print it. Returns the report."""
    jobs = [Job("G3", f, t, arm, 0, "main") for f, t in cells(facts) for arm in DEFENCES + CONTROLS]
    version = prompt_version()
    folder = out / "defence_check" / version
    # of the runner's progress line only the [n/15] is passed on
    run_jobs(jobs, facts, plan, backend_for, cache, folder, say=lambda line: say(line.split("]")[0] + "]"))
    result = {"cells": N_CELLS, "runs": len(jobs), "prompts": version, "config_version": plan["config_version"],
              "model": plan["models"]["main"], "rows": report([read_run(folder / f"{job_run_id(j, plan)}.jsonl") for j in jobs])}
    write_json(out / "defence_check.json", result)
    for r in result["rows"]:
        say(f"{r['status']}: {r['check']}: {r['value']} of {r['of']} (go: {r['go']})"
            + (f". If not: {r['if_not']}" if r["status"] == "no-go" else ""))
    return result
