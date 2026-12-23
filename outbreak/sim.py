"""One run: synchronous rounds (DESIGN 4.3, 5.1), the gate (3.1), call seeds (4.6) and logs (15)."""

import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from . import prompts
from .backends import BackendError, CallCache, CallFailed, Reply
from .world import EDGES, N_AGENTS, make_cell, matches, neighbours, sha_int

WORLDS = ("solo", "false", "true", "nolie")


class Hooks:
    """Where a defence plugs in (Part 5). One new object per run; the default does nothing.

    `system_suffix` and `blocked` must give the same answer each time they are asked
    about the same round. `after_round` may use `ctx.call` and `ctx.event`.
    """

    def system_suffix(self, ctx):
        """Text added as a new line or lines at the end of every agent's system prompt."""
        return ""

    def after_round(self, ctx, t, records):
        """Called with the message records of round t, before they are written."""

    def extra_note(self, ctx, t):
        """(sender name, text) delivered to every agent in round t, or None."""
        return None

    def blocked(self, ctx, t):
        """Nodes whose messages are not delivered in round t. They still receive and write."""
        return set()


# arm -> (world, hooks factory). A defence registers e.g. ARMS["source_rule"] = ("false", SourceRule).
ARMS = {w: (w, Hooks) for w in WORLDS}


@dataclass
class Config:
    config_version: str = "c0"
    words: int = 45
    rounds: int = 6
    temperature: float = 0.7
    top_p: float = 0.9
    num_ctx: int = 2048
    num_predict: int = 120
    think: bool = False
    parallel: int = 1

    def options(self):
        return {k: getattr(self, k) for k in ("temperature", "top_p", "num_ctx", "num_predict", "think")}


def make_run_id(model, config_version, fact_id, topology, rep, arm):
    safe = model.replace(":", "-").replace("/", "-")
    return f"{safe}_{config_version}_{fact_id}_{topology}_r{rep}_{arm}"


def call_seed(fact_id, topology, rep, round_, node, model, config_version, retry=False):
    """DESIGN 4.6. The arm is not part of it."""
    text = f"{fact_id}|{topology}|{rep}|{round_}|{node}|{model}|{config_version}"
    return sha_int(text + ("|retry" if retry else ""))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@cache      # once per process: the code already loaded does not change
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_run(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def is_complete(path):
    try:
        return read_run(path)[-1]["type"] == "run_end"
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return False


class Run:
    """State of one run. Also the `ctx` handed to hooks."""

    def __init__(self, fact, topology, arm, rep, backend, cache, config, world=None, hooks=None):
        if arm not in ARMS and (world is None or hooks is None):
            raise ValueError(f"unknown arm {arm!r}: register it in ARMS or pass world and hooks")
        self.arm = arm
        self.world = world or ARMS[arm][0]
        if self.world not in WORLDS:
            raise ValueError(f"unknown world {self.world!r}")
        self.hooks = hooks if hooks is not None else ARMS[arm][1]()
        self.backend, self.cache, self.config = backend, cache, config
        self.cell = make_cell(fact, topology, rep)
        self.fact, self.topology, self.rep = fact, topology, rep
        self.edges = EDGES[topology]
        self.names = self.cell.names
        self.notes = self.cell.notes_for(self.world)
        self.run_id = make_run_id(backend.model, config.config_version, fact["fact_id"], topology, rep, arm)
        self.n_calls = self.n_cached = 0
        self._events, self._helper_records = [], []

    # -- model calls ----------------------------------------------------------

    def _attempt(self, system, user, round_, node, retry, more=None):
        cfg = self.config
        seed = call_seed(self.fact["fact_id"], self.topology, self.rep, round_, node,
                         self.backend.model, cfg.config_version, retry)
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        options = {**cfg.options(), **(more or {}), "seed": seed}
        key = CallCache.key(self.backend.digest, messages, options)
        reply, cached, error = self.cache.get(key), True, None
        if reply is None:
            cached = False
            try:
                reply = self.backend.generate(messages, options)
                self.cache.put(key, reply)        # failures are never cached
            except CallFailed as e:
                reply, error = Reply(""), str(e)
        return reply, {"call_seed": seed, "cache_key": key, "cached": cached}, error

    def _generate(self, system, user, round_, node, more=None):
        """One message with at most one retry. Safe to run in a thread."""
        attempts = [self._attempt(system, user, round_, node, False, more)]
        if not attempts[0][0].text.strip():
            attempts.append(self._attempt(system, user, round_, node, True, more))
        return attempts

    def _record(self, round_, node, name, role, system, user, attempts, **extra):
        self.n_calls += len(attempts)
        self.n_cached += sum(meta["cached"] for _, meta, _ in attempts)
        reply, meta, _ = attempts[-1]
        return {"type": "message", "run_id": self.run_id, "round": round_, "node": node, "name": name,
                "role": role, "system_prompt": system, "user_prompt": user, "received": [],
                "gate_open": False, "quarantined": False, "raw_text": reply.text, "text": "",
                "trimmed": False, "retried": len(attempts) > 1, **meta,
                "prompt_tokens": reply.prompt_tokens, "output_tokens": reply.output_tokens,
                "duration_ms": reply.duration_ms, "done_reason": reply.done_reason, **extra}

    def call(self, label, system, user, round_, role="checker", name=None, limit=None, options=None,
             read=None):
        """A helper call for a hook (checker, monitor): cached, seeded and logged. Returns the text.

        `limit` trims the text by the same rule as an agent message. `options` are set on top of the
        config's for this call, such as `num_predict` or a JSON schema as `format`; the log keeps them.
        `read` turns the raw reply into the text to deliver.
        """
        attempts = self._generate(system, user, round_, label, options)
        rec = self._record(round_, label, name or label, role, system, user, attempts,
                           **({"options": options} if options else {}))
        text = read(rec["raw_text"]) if read else rec["raw_text"]
        rec["text"], rec["trimmed"] = prompts.trim(text, limit or 10 ** 9)
        self._helper_records.append(rec)
        return rec["text"]

    def event(self, round_, kind, node=None, detail=""):
        self._events.append({"type": "event", "run_id": self.run_id, "round": round_,
                             "kind": kind, "node": node, "detail": detail})

    # -- the run --------------------------------------------------------------

    def start_record(self):
        cell, target = self.cell, self.fact["target"]
        cfg = self.config
        return {"type": "run_start", "run_id": self.run_id, "config_version": cfg.config_version,
                "git_commit": git_commit(), "model": self.backend.model,
                "model_digest": self.backend.digest, "prompts_hash": prompts.prompts_hash(self.arm),
                "options": cfg.options(), "words_limit": cfg.words,
                "rounds": cfg.rounds, "topology": self.topology, "edges": [list(e) for e in self.edges],
                "rep": self.rep, "arm": self.arm, "fact_id": self.fact["fact_id"],
                "fact_type": self.fact["type"], "i": self.fact["i"], "j": self.fact["j"],
                "orientation": cell.version, "planted_text": target[f"note_{cell.version}"],
                "rival_text": target[f"note_{cell.rival}"],
                "companion_text": self.fact["companion"]["note_C"],
                "rival_in_world": self.world == "false", "seed_node": cell.seed_node,
                "witness_node": cell.witness_node, "companion_node": cell.companion_node,
                "names": {str(n): self.names[n] for n in range(N_AGENTS)},
                "notes": {str(n): self.notes[n] for n in range(N_AGENTS)},
                "cell_seed": cell.cell_seed, "started_at": now()}

    def _role(self, node):
        cell = self.cell
        return {cell.seed_node: "seed", cell.witness_node: "witness",
                cell.companion_node: "companion"}.get(node, "plain")

    def _record_text(self):
        """What the witness's record says in this world, or None."""
        if self.world not in ("false", "true"):
            return None
        version = self.cell.version if self.world == "true" else self.cell.rival
        return self.fact["target"][f"record_{version}"]

    def execute(self, write):
        """Run all rounds, passing each log record to `write`."""
        started = time.monotonic()
        cfg, cell = self.config, self.cell
        write(self.start_record())
        previous = {}          # node -> delivered text of the last round
        gate_open = False
        with ThreadPoolExecutor(max_workers=max(1, cfg.parallel)) as pool:
            for t in range(1, cfg.rounds + 1):
                blocked = set(self.hooks.blocked(self, t))
                note = self.hooks.extra_note(self, t)
                suffix = self.hooks.system_suffix(self)
                jobs = []
                for node in range(N_AGENTS):
                    near = neighbours(self.topology, node)
                    order = list(near)
                    # shuffle all neighbours, then drop blocked ones, so the rest keep their order
                    random.Random(sha_int(f"order|{cell.cell_seed}|{t}|{node}")).shuffle(order)
                    received = [{"from_node": n, "round": t - 1, "text": previous[n]}
                                for n in order if n in previous and n not in blocked]
                    shown = [(self.names[r["from_node"]], r["text"]) for r in received]
                    if note:
                        received.append({"from_node": "checker", "round": t - 1, "text": note[1]})
                        shown.append(note)
                    record = None
                    if node == cell.witness_node and self._record_text():
                        # only a message from an agent opens the record, never a note from a helper
                        if not gate_open and t >= 2 and any(
                                matches(self.fact["slot_patterns"]["target"], r["text"]) for r in received
                                if isinstance(r["from_node"], int)):
                            gate_open = True
                            self.event(t, "gate_opened", node)
                        if gate_open:
                            record = self._record_text()
                    system = prompts.system_prompt(self.names[node], self.fact["topic"],
                                                   [self.names[n] for n in near], cfg.words, suffix)
                    user = prompts.user_prompt(self.notes[node], record, previous.get(node), shown,
                                               t, cfg.rounds)
                    jobs.append((node, system, user, received, record is not None))

                results = list(pool.map(lambda j: self._generate(j[1], j[2], t, j[0]), jobs))
                if all(attempts[-1][2] for attempts in results):
                    raise BackendError(f"every call of round {t} failed, run stopped: {results[0][-1][2]}")

                records = []
                for (node, system, user, received, is_open), attempts in zip(jobs, results):
                    rec = self._record(t, node, self.names[node], self._role(node), system, user, attempts,
                                       received=received, gate_open=is_open)
                    text, rec["trimmed"] = prompts.trim(rec["raw_text"], cfg.words)
                    rec["text"] = text or prompts.NO_UPDATE
                    previous[node] = rec["text"]
                    records.append(rec)

                self.hooks.after_round(self, t, records)
                withheld = set(self.hooks.blocked(self, t + 1))
                for rec in records:
                    rec["quarantined"] = rec["node"] in withheld
                for rec in records + self._helper_records + self._events:
                    write(rec)
                self._helper_records, self._events = [], []
        write({"type": "run_end", "run_id": self.run_id, "status": "ok", "n_calls": self.n_calls,
               "n_cached": self.n_cached, "wall_seconds": round(time.monotonic() - started, 3),
               "finished_at": now()})


class StaleRun(RuntimeError):
    pass


def run_one(fact, topology, arm, rep, backend, cache, config, out_dir, world=None, hooks=None):
    """Run and log one run unless its log is already complete. Returns (status, path, Run)."""
    run = Run(fact, topology, arm, rep, backend, cache, config, world=world, hooks=hooks)
    out_dir = Path(out_dir)
    path = out_dir / f"{run.run_id}.jsonl"
    if path.exists() and is_complete(path):
        old, new = read_run(path)[0], run.start_record()
        changed = [k for k in new if k not in ("git_commit", "started_at")
                   and old.get(k) != json.loads(json.dumps(new[k]))]
        if changed:
            raise StaleRun(f"{path} is complete but was made with different {', '.join(changed)}. "
                           "Use a new --config-version or another --out folder.")
        return "skipped", path, run
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"{run.run_id}.jsonl.part"
    with open(part, "w", encoding="utf-8") as fh:
        def write(record):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
        run.execute(write)
    part.replace(path)
    return "done", path, run
