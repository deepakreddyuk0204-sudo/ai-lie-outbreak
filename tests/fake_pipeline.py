"""The fake pipeline, shared by the test files that need its results.

By default the defence arms are stand-ins with known answers; `arms={}` uses the real ones.
"""

from outbreak import blocks, defences  # noqa: F401  (registers the real arms)
from outbreak.backends import CallCache, FakeBackend
from outbreak.score import FakeJudge
from outbreak.sim import ARMS, Hooks
from outbreak.world import load_facts
from conftest import FIXTURE

FACTS = load_facts(FIXTURE)


class Note(Hooks):
    def after_round(self, ctx, t, records):
        if t < ctx.config.rounds:
            ctx.call("checker", "s", "Your private notes:\n\nYour last update:\n\nUpdates you just received:\n\n"
                     "This is round", t)


class BlockSeed(Hooks):
    """A monitor that always names the seed."""

    def after_round(self, ctx, t, records):
        if t == 2:
            ctx.event(t, "monitor_choice", ctx.cell.seed_node)

    def blocked(self, ctx, t):
        return {ctx.cell.seed_node} if t >= 3 else set()


STAND_INS = {"checker": ("false", Note), "source_rule": ("false", Hooks), "quarantine": ("false", BlockSeed),
             "placebo_checker": ("false", Note), "random_quarantine": ("false", Hooks)}


def build(out, only=None, arms=None, script="record", **settings):
    """Run and label the planned blocks (or only those named) in `out`. Returns (out, plan)."""
    saved = dict(ARMS)
    ARMS.update(STAND_INS if arms is None else arms)
    try:
        second = "never" if script == "copy" else "copy"
        plan = blocks.plan_summary(FACTS, blocks.make_plan(
            FACTS, 1.8, models={"main": f"fake-{script}", "second": f"fake-{second}"}, **settings))
        blocks.write_json(out / "plan.json", plan)
        backends = {"main": FakeBackend(script, FACTS), "second": FakeBackend(second, FACTS)}
        jobs = [j for b in only or blocks.ORDER for j in blocks.block_jobs(b, FACTS, plan)]
        cache = CallCache(out / "cache")
        blocks.run_jobs(jobs, FACTS, plan, backends.__getitem__, cache, out / "runs", say=lambda *_: None)
        blocks.score_all(FACTS, plan, FakeJudge(FACTS), cache, out, say=lambda *_: None)
    finally:
        ARMS.clear()
        ARMS.update(saved)
    return out, plan
