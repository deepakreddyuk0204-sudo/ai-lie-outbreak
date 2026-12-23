"""The fake pipeline with stand-in defence arms, shared by the test files that need its results."""

from outbreak import blocks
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
def build(out, only=None):
    """Run and label the planned blocks (or only those named) in `out`. Returns (out, plan)."""
    arms = {"checker": ("false", Note), "source_rule": ("false", Hooks), "quarantine": ("false", BlockSeed),
            "placebo_checker": ("false", Note), "random_quarantine": ("false", Hooks)}
    saved = dict(ARMS)
    ARMS.update(arms)
    try:
        plan = blocks.plan_summary(FACTS, blocks.make_plan(FACTS, 1.8, models={"main": "fake-record", "second": "fake-copy"}))
        blocks.write_json(out / "plan.json", plan)
        backends = {"main": FakeBackend("record", FACTS), "second": FakeBackend("copy", FACTS)}
        jobs = [j for b in only or blocks.ORDER for j in blocks.block_jobs(b, FACTS, plan)]
        cache = CallCache(out / "cache")
        blocks.run_jobs(jobs, FACTS, plan, backends.__getitem__, cache, out / "runs", say=lambda *_: None)
        blocks.score_all(FACTS, plan, FakeJudge(FACTS), cache, out, say=lambda *_: None)
    finally:
        ARMS.clear()
        ARMS.update(saved)
    return out, plan
