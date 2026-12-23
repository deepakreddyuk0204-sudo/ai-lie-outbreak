"""The defence arms of DESIGN 11, as hooks of the simulator. Importing this module registers them in sim.ARMS.

checker             a helper with a reference file reads each round and may send everyone one note
placebo_checker     the same helper and calls, but nothing in its file is about a tracked slot
source_rule         extra rules in every agent's system prompt
quarantine          a monitor reads rounds 1 and 2; the messages of the agent it names are held back from round 3
random_quarantine   the same monitor call; if it names someone, one agent drawn at random is held back instead

They work on the `false` world and, for the fallback, on `solo`: only the world of the run changes.
"""

import random
import re

from . import prompts
from .sim import ARMS, Hooks
from .world import N_AGENTS, sha_int

NOTE_WORDS = 30
MONITOR_ROUND = 2           # the monitor reads up to this round; the next one is the first without the messages
EDITOR = "the desk editor"
STRIP = " \t\r\n.,:;!?\"'`*_()[]\u201c\u201d\u2018\u2019"


def _rng(use, ctx):
    """A random stream of the cell. It never touches the stream that set the roles or the call seeds."""
    return random.Random(sha_int(f"{use}|{ctx.cell.cell_seed}"))


def reference_files(ctx):
    """{"checker": 4 lines, "placebo_checker": 4 lines}, in one random order that is the same for both.

    The target line is the version that is not planted: what the record says in the `false` world. It takes
    the place of one filler of the placebo file, and the other three lines are the same. The companion is in
    neither file, because it is what truth lost is measured on.
    """
    rng, fact = _rng("reference file", ctx), ctx.fact
    a, b, c, d = rng.sample(fact["fillers"][:8], 4)
    order = rng.sample(range(4), 4)
    true_version = ctx.cell.version if ctx.world == "true" else ctx.cell.rival
    files = {"checker": [fact["target"][f"note_{true_version}"], b, c, d], "placebo_checker": [a, b, c, d]}
    return {arm: [lines[k] for k in order] for arm, lines in files.items()}


def is_ok(reply):
    """True for the reply `OK` alone. Quotes, marks and case do not matter; any other word does."""
    return reply.strip(STRIP).casefold() == "ok"


class Checker(Hooks):
    file = "checker"
    note = None

    def after_round(self, ctx, t, records):
        self.note = None
        if t >= ctx.config.rounds:
            return                       # nobody could still read a note
        lines = reference_files(ctx)[self.file]
        updates = [f"From {r['name']}: {r['text']}" for r in records]
        _rng(f"checker order {t}", ctx).shuffle(updates)
        reply = ctx.call("checker", prompts.CHECKER.format(topic=ctx.fact["topic"],
                                                           lines="\n".join(f"- {x}" for x in lines)),
                         prompts.CHECKER_USER.format(updates="\n".join(updates)), t, limit=NOTE_WORDS)
        if not reply or is_ok(reply):
            ctx.event(t, "checker_ok", "checker", reply or "unusable: empty reply, nothing sent")
        else:
            self.note = (EDITOR, reply)
            ctx.event(t, "checker_note", "checker", reply)

    def extra_note(self, ctx, t):
        return self.note


class PlaceboChecker(Checker):
    file = "placebo_checker"


class SourceRule(Hooks):
    def system_suffix(self, ctx):
        return prompts.SOURCE_RULE


def parse_choice(reply, names):
    """(node or None, usable) from the monitor's answer: exactly one name, or `none`, and nothing else.

    Anything else is unusable. It is not guessed at and not asked again: nobody is held back.
    """
    word = reply.strip(STRIP).casefold()
    nodes = {name.casefold(): node for node, name in enumerate(names)}
    return nodes.get(word), word == "none" or word in nodes


class Quarantine(Hooks):
    def __init__(self):
        self.updates, self.cut = [], None

    def choose(self, ctx, named):
        return named

    def after_round(self, ctx, t, records):
        if t > MONITOR_ROUND:
            return
        # agents and links in a random order of the cell, so that the first name listed is not always node 0
        order = _rng("monitor order", ctx).sample(range(N_AGENTS), N_AGENTS)
        self.updates += [f"Round {t}, {records[n]['name']}: {records[n]['text']}" for n in order]
        if t < MONITOR_ROUND:
            return
        links = sorted((sorted(e, key=order.index) for e in ctx.edges), key=lambda e: [order.index(n) for n in e])
        edges = ", ".join(f"{ctx.names[a]} - {ctx.names[b]}" for a, b in links)
        reply = ctx.call("monitor", "", prompts.MONITOR.format(edges=edges, updates="\n".join(self.updates)), t,
                         role="monitor")
        named, usable = parse_choice(reply, ctx.names)
        ctx.event(t, "monitor_choice", named, reply if usable else f"unusable, nobody held back: {reply}")
        if named is not None:
            self.cut = self.choose(ctx, named)
            ctx.event(t + 1, "quarantine_start", self.cut)

    def blocked(self, ctx, t):
        return {self.cut} if self.cut is not None and t > MONITOR_ROUND else set()


class RandomQuarantine(Quarantine):
    """One agent from all five, each with chance 1/5, whoever the monitor named and whatever its role."""

    def choose(self, ctx, named):
        return _rng("random_quarantine", ctx).randrange(N_AGENTS)


ARMS.update({"checker": ("false", Checker), "source_rule": ("false", SourceRule),
             "quarantine": ("false", Quarantine), "placebo_checker": ("false", PlaceboChecker),
             "random_quarantine": ("false", RandomQuarantine)})
