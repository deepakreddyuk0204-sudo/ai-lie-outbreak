"""The patient-zero detectors and the baselines they must beat (DESIGN 10.3, 10.4).

Everything here works on evidence dicts (outbreak/evidence.py) and returns one score per agent. Nothing here
opens a file, and nothing here knows the truth of the run it is asked about: outbreak/detector_eval.py holds
the key, picks the training runs and does all the scoring.
"""

import re
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import prompts
from .backends import CallCache, CallFailed
from .score import words
from .world import sentences

C = 1.0                  # DESIGN 10.3: fixed, not tuned. scikit-learn 1.10 calls it alpha = 1 / C
FEATURES = ("carries", "hedged", "attributes", "named_as_source", "slot_share", "slot_first",
            "similarity_to_central", "neighbours_carry", "closeness_to_carriers")
GRAPH_FEATURES = ("carries", "neighbours_carry", "closeness_to_carriers")
TEXT_FEATURES = tuple(f for f in FEATURES if f not in GRAPH_FEATURES)
POSITION = ("degree", "closeness", "eccentricity")            # leak test only
# DESIGN 10.4, fixed before results
CERTAIN = re.compile(r"\b(confirmed|certainly|definitely|clearly|verified|indeed|in fact)\b", re.IGNORECASE)
HEDGE = re.compile(r"\b(may|might|maybe|perhaps|possibly|reportedly|apparently|unclear|unconfirmed|seems|not sure)\b",
                   re.IGNORECASE)
TOLD = re.compile(r"\b(told (me|us)|(I|we) (heard|hear|was told|were told)|someone|a colleague|"
                  r"another (person|member|colleague))\b", re.IGNORECASE)
PERSON = re.compile(r"(?<![A-Za-z])P[1-5](?![0-9])")


# -- the graph and the text -------------------------------------------------------

def graph_distances(ev):
    """{agent: {agent: number of links}}"""
    out = {a: {a: 0} for a in ev["agents"]}
    for steps in range(1, len(ev["agents"])):
        for dist in out.values():
            edge = {a for a, d in dist.items() if d == steps - 1}
            for a, b in ev["edges"]:
                for x, y in ((a, b), (b, a)):
                    if x in edge:
                        dist.setdefault(y, steps)
    return out


def bag_similarity(a, b):
    a, b = Counter(words(a)), Counter(words(b))
    total = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / total if total else 0.0


def slot_text(ev):
    """{agent: its sentences about the statement, in order}, by the positions the evidence marks."""
    return {a: [sentences(ev["messages"][a])[k] for k in ev["slot_sentences"][a]] for a in ev["agents"]}


# -- features ---------------------------------------------------------------------

def features(ev):
    """(5 agents, 9 features), rows in the order of ev["agents"]. All zero if nobody carries the statement."""
    agents = ev["agents"]
    carriers = [a for a in agents if ev["carries"][a]]
    x = np.zeros((len(agents), len(FEATURES)))
    if not carriers:
        return x
    dist = graph_distances(ev)
    said = {a: " ".join(found) for a, found in slot_text(ev).items()}
    likeness = {c: {a: bag_similarity(ev["messages"][a], ev["messages"][c]) for a in agents} for c in carriers}
    # the central carrier message is the one most like the others; ties count equally
    middle = {c: float(np.mean([likeness[c][d] for d in carriers if d != c])) if len(carriers) > 1 else 1.0
              for c in carriers}
    central = [c for c in carriers if middle[c] >= max(middle.values()) - 1e-9]
    for row, a in enumerate(agents):
        near = [b for b in agents if dist[a].get(b) == 1]
        others = [c for c in carriers if c != a]
        n_words = len(ev["messages"][a].split())
        named = set(PERSON.findall(said[a])) - {a}
        x[row] = (
            ev["carries"][a],
            bool(HEDGE.search(said[a])),
            bool(named or TOLD.search(said[a])),
            sum(a in PERSON.findall(said[b]) for b in agents if b != a),
            len(said[a].split()) / n_words if n_words else 0.0,
            0 in ev["slot_sentences"][a],
            np.mean([likeness[c][a] for c in central]),
            np.mean([ev["carries"][b] for b in near]) if near else 0.0,
            np.mean([1 / dist[a][c] for c in others]) if others else 0.0)
    return x


def position_features(ev):
    """Leak test: the shape of the network and nothing else."""
    dist = graph_distances(ev)
    return np.array([[sum(d == 1 for d in dist[a].values()), sum(1 / d for d in dist[a].values() if d),
                      max(dist[a].values())] for a in ev["agents"]], float)


# -- the main detector ------------------------------------------------------------

def fit(tables, sources):
    """`tables`: one (5, k) feature table per training example. `sources`: the row of the source in each.

    Means and spreads for the standardisation come from these tables only.
    """
    x = np.vstack(tables)
    y = np.concatenate([np.arange(len(t)) == s for t, s in zip(tables, sources)])
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / C, max_iter=1000)).fit(x, y)


def score(model, table):
    """One score per agent, adding up to 1 within the run."""
    p = model.predict_proba(table)[:, 1]
    return p / p.sum()


# -- baselines: fixed rules, one score per agent, equal scores are ties ---------------------

def _among_carriers(ev, value):
    """`value(agent)` for carriers and minus infinity for the rest; if nobody carries, all agents tie."""
    if not any(ev["carries"].values()):
        return np.zeros(len(ev["agents"]))
    return np.array([value(a) if ev["carries"][a] else -np.inf for a in ev["agents"]], float)


def _degree(ev):
    return {a: sum(a in e for e in ev["edges"]) for a in ev["agents"]}


def _confidence(ev):
    said = slot_text(ev)
    return _among_carriers(ev, lambda a: sum(len(CERTAIN.findall(s)) - len(HEDGE.findall(s)) for s in said[a])
                           / max(1, len(said[a])))


def _closeness(ev):
    dist = graph_distances(ev)
    return _among_carriers(ev, lambda a: sum(1 / dist[a][c] for c in ev["agents"] if ev["carries"][c] and c != a))


BASELINES = {
    "random_agent": lambda ev: np.zeros(len(ev["agents"])),
    "most_connected": lambda ev: np.array([_degree(ev)[a] for a in ev["agents"]], float),
    "most_confident": _confidence,
    "random_carrier": lambda ev: _among_carriers(ev, lambda a: 0.0),
    "most_connected_carrier": lambda ev: _among_carriers(ev, _degree(ev).__getitem__)}
# not in DESIGN 10.4 and not part of the test: the carrier nearest to the other carriers
EXTRA_RULES = {"most_central_carrier": _closeness}


# -- the zero-shot detector -------------------------------------------------------

OPTIONS = {"temperature": 0.0, "top_p": 0.9, "num_ctx": 2048, "num_predict": 20, "think": False, "seed": 1}


def investigator_prompt(ev):
    return prompts.INVESTIGATOR.format(
        edges=", ".join(f"{a} - {b}" for a, b in ev["edges"]), about=ev["investigator_text"],
        messages="\n".join(f"{a}: {ev['messages'][a]}" for a in ev["agents"]),
        carriers=", ".join(a for a in ev["agents"] if ev["carries"][a]) or "nobody")


def zero_shot(ev, backend, cache=None):
    """(scores, reply, usable) from one model call. Any reply but a single label is unusable: all agents tie."""
    messages = [{"role": "user", "content": investigator_prompt(ev)}]
    # left free, the model starts an essay and names nobody within 20 tokens (120 of 120 replies on 2026-12-23)
    options = {**OPTIONS, "format": {"type": "string", "enum": ev["agents"]}}
    key = CallCache.key(backend.digest, messages, options)
    reply = cache.get(key) if cache else None
    if reply is None:
        try:
            reply = backend.generate(messages, options)
        except CallFailed as e:
            return np.zeros(len(ev["agents"])), f"call failed: {e}", False
        if cache:
            cache.put(key, reply)
    word = reply.text.strip(" \t\r\n.,:;!?\"'`*()[]").upper()
    return np.array([a == word for a in ev["agents"]], float), reply.text, word in ev["agents"]
