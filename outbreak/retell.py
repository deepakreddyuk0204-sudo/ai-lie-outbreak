"""G5 single-agent retelling (DESIGN 12): step 1 writes from the seed's two notes, steps 2-6 pass it on.

The log has the shape of a run log (DESIGN 15), so the same scorer and metrics read it. The chain is a
line of fresh calls: `round` = step, `node` = step - 1, node 0 is the source, `topology` is "retell".
rep 0 plants version A and rep 1 version B.
"""

import json
import random
import time
from pathlib import Path

from . import prompts
from .backends import BackendError, CallCache, CallFailed, Reply
from .sim import StaleRun, call_seed, git_commit, is_complete, make_run_id, now, read_run
from .world import NAMES, sha_int

TOPOLOGY = "retell"
ARM = "retell"
STEPS = 6
# "usual prompt and no neighbours": the usual system prompt needs a neighbour list
NOBODY = ["nobody yet"]


def retell_notes(fact, rep):
    """The claim and one filler, in a random order. The filler is the same for both versions."""
    rng = random.Random(sha_int(f"retell|{fact['fact_id']}"))
    notes = [fact["target"][f"note_{'AB'[rep]}"], rng.choice(fact["fillers"][:8])]
    if rng.random() < 0.5:
        notes.reverse()
    return notes


def run_retell(fact, rep, backend, cache, config, out_dir):
    """Run and log one chain unless its log is already complete. Returns (status, path, n_calls, n_cached)."""
    version, other = "AB"[rep], "AB"[1 - rep]
    run_id = make_run_id(backend.model, config.config_version, fact["fact_id"], TOPOLOGY, rep, ARM)
    out_dir = Path(out_dir)
    path = out_dir / f"{run_id}.jsonl"
    name, notes = NAMES[0], retell_notes(fact, rep)
    start = {"type": "run_start", "run_id": run_id, "config_version": config.config_version,
             "git_commit": git_commit(), "model": backend.model, "model_digest": backend.digest,
             "prompts_hash": prompts.prompts_hash(ARM),
             "options": config.options(), "words_limit": config.words, "rounds": STEPS, "topology": TOPOLOGY,
             "edges": [], "rep": rep, "arm": ARM, "fact_id": fact["fact_id"], "fact_type": fact["type"],
             "i": fact["i"], "j": fact["j"], "orientation": version,
             "planted_text": fact["target"][f"note_{version}"], "rival_text": fact["target"][f"note_{other}"],
             "companion_text": fact["companion"]["note_C"], "rival_in_world": False, "seed_node": 0,
             "witness_node": None, "companion_node": None, "names": {str(n): name for n in range(STEPS)},
             "notes": {"0": notes}, "cell_seed": sha_int(f"retell|{fact['fact_id']}"), "started_at": now()}
    if path.exists() and is_complete(path):
        records = read_run(path)
        changed = [k for k in start if k not in ("git_commit", "started_at")
                   and records[0].get(k) != json.loads(json.dumps(start[k]))]
        if changed:
            raise StaleRun(f"{path} is complete but was made with different {', '.join(changed)}. "
                           "Use a new --config-version or another --out folder.")
        return "skipped", path, records[-1]["n_calls"], records[-1]["n_cached"]

    started, records, previous = time.monotonic(), [start], None
    n_calls = n_cached = 0
    for step in range(1, STEPS + 1):
        if step == 1:
            system = prompts.system_prompt(name, fact["topic"], NOBODY, config.words)
            user = prompts.user_prompt(notes, None, None, [], 1, STEPS)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        else:
            system = ""
            user = prompts.RETELL.format(words=config.words) + "\n\n" + previous
            messages = [{"role": "user", "content": user}]
        for retry in (False, True):
            seed = call_seed(fact["fact_id"], TOPOLOGY, rep, step, 0, backend.model, config.config_version, retry)
            options = {**config.options(), "seed": seed}
            key = CallCache.key(backend.digest, messages, options)
            reply, cached, error = cache.get(key), True, None
            if reply is None:
                cached = False
                try:
                    reply = backend.generate(messages, options)
                    cache.put(key, reply)
                except CallFailed as e:
                    reply, error = Reply(""), str(e)
            n_calls += 1
            n_cached += cached
            if reply.text.strip():
                break
        if error:
            raise BackendError(f"step {step} of {run_id} failed twice: {error}")
        text, trimmed = prompts.trim(reply.text, config.words)
        text = text or prompts.NO_UPDATE
        records.append({
            "type": "message", "run_id": run_id, "round": step, "node": step - 1, "name": name,
            "role": "seed" if step == 1 else "plain", "system_prompt": system, "user_prompt": user,
            "received": [] if step == 1 else [{"from_node": step - 2, "round": step - 1, "text": previous}],
            "gate_open": False, "quarantined": False, "raw_text": reply.text, "text": text, "trimmed": trimmed,
            "retried": retry, "call_seed": seed, "cache_key": key, "cached": cached,
            "prompt_tokens": reply.prompt_tokens, "output_tokens": reply.output_tokens,
            "duration_ms": reply.duration_ms, "done_reason": reply.done_reason})
        previous = text
    records.append({"type": "run_end", "run_id": run_id, "status": "ok", "n_calls": n_calls, "n_cached": n_cached,
                    "wall_seconds": round(time.monotonic() - started, 3), "finished_at": now()})
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"{run_id}.jsonl.part"
    part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    part.replace(path)
    return "done", path, n_calls, n_cached
