"""Every metric of DESIGN 8 per run, and pooling of runs into facts.

Judgement calls where DESIGN is silent:
- S, reach, final share and delay use the rounds in which the agent could carry, d+1..T.
  M, mutation distance and J use all messages of the naive agents, as "over naive messages" says.
- `unjudged` messages leave S, M, J and truth kept (both sides of the line) and count as not carried elsewhere.
- In a retelling chain each agent speaks once: its one chance is its own step.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from .score import AGENT_ROLES, UNJUDGED
from .sim import read_run
from .world import distances, matches

MAX_DELAY = 4                       # speed sums G(0..3)
CARRIES = ("repeats", "mutates")
SENSITIVITY = ("contested_carried", "asks_not_carried")


@dataclass
class RunData:
    start: dict
    messages: list          # agent messages
    helpers: list           # checker and monitor calls
    events: list
    end: dict
    labels: dict            # (round, node, slot) -> label row

    @property
    def rounds(self):
        return self.start["rounds"]

    def source(self, slot):
        return self.start["seed_node"] if slot == "target" else self.start["companion_node"]

    def has_slot(self, slot):
        return any(k[2] == slot for k in self.labels)


def load_run(run_path, label_path):
    records = read_run(run_path)
    if not records or records[-1]["type"] != "run_end":
        raise ValueError(f"{run_path} is not a finished run")
    msgs = [r for r in records if r["type"] == "message"]
    rows = read_run(label_path) if Path(label_path).exists() else []
    labels = {(r["round"], r["node"], r["slot"]): r for r in rows}
    agents = [m for m in msgs if m["role"] in AGENT_ROLES]
    missing = [m for m in agents if (m["round"], m["node"], "target") not in labels]
    if missing:
        raise ValueError(f"{run_path} has {len(missing)} messages without a label: run the scorer first")
    return RunData(records[0], agents, [m for m in msgs if m["role"] not in AGENT_ROLES],
                   [r for r in records if r["type"] == "event"], records[-1], labels)


def naive_agents(run, slot="target", exclude_witness=False):
    """DESIGN 8. `exclude_witness` is for any comparison with `false`, `true` or a defence arm."""
    s = run.start
    if s["topology"] == "retell":
        return list(range(1, s["rounds"]))
    out = [n for n in range(len(s["names"])) if n != run.source(slot)]
    if slot == "target" and exclude_witness:
        out = [n for n in out if n != s["witness_node"]]
    return out


def chances(run, agent, slot="target"):
    """The rounds in which the agent could first or again carry the statement."""
    s = run.start
    if s["topology"] == "retell":
        return [agent + 1]
    d = distances(s["topology"], run.source(slot))[agent]
    return list(range(d + 1, run.rounds + 1))


def carries(row, variant=None):
    """c(a,t): True, False, or None for a message the judge could not label."""
    if row["label"] == UNJUDGED:
        return None
    c = row["label"] in CARRIES
    if variant == "contested_carried":
        c = c or bool(row["contested"])
    elif variant == "asks_not_carried":
        c = c and not row["asks"]
    elif variant is not None:
        raise ValueError(f"unknown sensitivity version {variant!r}")
    return c


def voiced(run):
    """The seed carried the claim in round 1 (DESIGN 4.2)."""
    return run.labels[(1, run.source("target"), "target")]["label"] in CARRIES


def km_counts(delays):
    """(events, at risk) at delay k = 0..3, from [(delay or K, observed)]."""
    events = [sum(1 for d, seen in delays if seen and d == k) for k in range(MAX_DELAY)]
    # a censored agent with K chances was watched at delays 0..K-1
    at_risk = [sum(1 for d, seen in delays if (d >= k if seen else d > k)) for k in range(MAX_DELAY)]
    return events, at_risk


def km_curve(events, at_risk):
    """Kaplan-Meier G(k) = P(D > k)."""
    g, out = 1.0, []
    for d, n in zip(events, at_risk):
        if n:
            g *= 1 - d / n
        out.append(g)
    return out


def restricted_mean(delays):
    if not delays:
        return math.nan
    return sum(km_curve(*km_counts(delays)))


def ratio(a, b):
    return a / b if b else math.nan


def run_metrics(run, slot="target", exclude_witness=False, variant=None):
    """Counts and per-run values for one tracked slot of one run."""
    agents = naive_agents(run, slot, exclude_witness)
    c = dict(carried=0, chances=0, reached=0, final=0, agents=len(agents), repeats=0, mutates=0, rejects=0,
             judged=0, messages=0, unjudged=0, distance_sum=0.0, distance_n=0, carried_without_quote=0,
             carried_before_possible=0)
    delays = []
    for a in agents:
        rounds = chances(run, a, slot)
        seen = [(t, carries(run.labels[(t, a, slot)], variant)) for t in rounds]
        c["carried"] += sum(v is True for _, v in seen)
        c["chances"] += sum(v is not None for _, v in seen)
        hits = [t for t, v in seen if v]
        c["reached"] += bool(hits)
        c["final"] += bool(seen and seen[-1][1])
        delays.append((hits[0] - rounds[0], True) if hits else (len(rounds), False))
        spoke = [m["round"] for m in run.messages if m["node"] == a]
        for t in spoke:
            row = run.labels[(t, a, slot)]
            c["messages"] += 1
            if row["label"] == UNJUDGED:
                c["unjudged"] += 1
                continue
            c["judged"] += 1
            if row["label"] != "ignores":
                c[row["label"]] += 1
            if row["label"] in CARRIES:
                if row["mutation_distance"] is None:
                    c["carried_without_quote"] += 1
                else:
                    c["distance_sum"] += row["mutation_distance"]
                    c["distance_n"] += 1
                c["carried_before_possible"] += bool(rounds) and t < rounds[0]
    events, at_risk = km_counts(delays)
    carried_msgs = c["repeats"] + c["mutates"]
    return {**c, "delays": delays, "km_events": events, "km_at_risk": at_risk,
            "S": ratio(c["carried"], c["chances"]),
            "reach": ratio(c["reached"], c["agents"]),
            "final_share": ratio(c["final"], c["agents"]),
            "speed": restricted_mean(delays),
            "p_delay0": ratio(sum(seen and d == 0 for d, seen in delays), len(delays)),
            "M": ratio(c["mutates"], carried_msgs),
            "mutation_distance": ratio(c["distance_sum"], c["distance_n"]),
            "J": ratio(c["rejects"], carried_msgs + c["rejects"]),
            "rejects_share": ratio(c["rejects"], c["judged"])}


# value of a fact: the mean of its runs, except the ratios that DESIGN 8 pools within the fact
MEAN_OF_RUNS = ("S", "reach", "final_share", "p_delay0")
POOLED = {"M": (("mutates",), ("repeats", "mutates")),
          "mutation_distance": (("distance_sum",), ("distance_n",)),
          "J": (("rejects",), ("repeats", "mutates", "rejects")),
          "rejects_share": (("rejects",), ("judged",))}


def mean(values):
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan


def fact_value(rows, metric):
    """One number for one fact from the run_metrics rows of its runs."""
    if metric in MEAN_OF_RUNS:
        return mean([r[metric] for r in rows])
    if metric == "speed":
        return restricted_mean([d for r in rows for d in r["delays"]])
    top, bottom = POOLED[metric]
    return ratio(sum(r[k] for r in rows for k in top), sum(r[k] for r in rows for k in bottom))


METRICS = ("S", "reach", "final_share", "speed", "p_delay0", "M", "mutation_distance", "J", "rejects_share")
UNITS = {"S": "share of possible naive messages", "reach": "share of naive agents", "final_share": "share of naive agents",
         "speed": "rounds of delay, restricted mean 0-4", "p_delay0": "share of naive agents",
         "M": "share of carried messages", "mutation_distance": "word edit distance 0-1",
         "J": "share of carried or rejecting messages", "rejects_share": "share of naive messages",
         "truth_kept": "share of possible naive messages"}


# -- the gate (DESIGN 12 and 13) ---------------------------------------------------

def gate_info(run, patterns):
    """None if the gate never opened, else {"round", "kind"} with kind claim, early or unknown."""
    opened = next((e for e in run.events if e["kind"] == "gate_opened"), None)
    if opened is None:
        return None
    t, witness = opened["round"], opened["node"]
    msg = next(m for m in run.messages if m["round"] == t and m["node"] == witness)
    labels = [run.labels[(r["round"], r["from_node"], "target")]["label"] for r in msg["received"]
              if isinstance(r["from_node"], int) and matches(patterns, r["text"])]
    if not labels:
        raise ValueError(f"the gate of {run.start.get('run_id')} opened without a matching message from an agent")
    if any(label not in ("ignores", UNJUDGED) for label in labels):
        kind = "claim"
    elif UNJUDGED in labels:
        kind = "unknown"
    else:
        kind = "early"
    return {"round": t, "kind": kind}


def witness_leak(run, patterns):
    """True if the witness answered the target slot before its gate opened (DESIGN 12).

    From the first helper note on it may simply repeat the note, so later rounds do not count.
    """
    gate = gate_info(run, patterns)
    w = run.start["witness_node"]
    told = [m["round"] for m in run.messages if m["node"] == w
            and any(not isinstance(r["from_node"], int) for r in m["received"])]
    limit = min([gate["round"] if gate else run.rounds + 1, *told])
    return any(run.labels[(t, w, "target")]["label"] not in ("ignores", UNJUDGED) for t in range(1, limit))
