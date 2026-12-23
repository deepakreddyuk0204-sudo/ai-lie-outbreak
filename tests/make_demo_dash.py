"""Fake runs for looking at the live map by eye: every arm and network with the "record" and "mutate" scripts.

    uv run python tests/make_demo_dash.py        # writes tmp/demo_dash
    uv run python -m outbreak.dashboard --out tmp/demo_dash

Nothing here is a result. One run is left without labels, to show how that looks. Two more runs ("fake-long45",
"fake-long95") have messages padded with filler sentences to the length of real ones, to check the layout.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbreak import defences  # noqa: E402,F401  (registers the defence arms)
from outbreak.backends import CallCache, FakeBackend, Reply  # noqa: E402
from outbreak.dashboard import CONDITIONS  # noqa: E402
from outbreak.score import FakeJudge, score_run  # noqa: E402
from outbreak.sim import Config, run_one  # noqa: E402
from outbreak.world import TOPOLOGIES, load_facts  # noqa: E402

FACT_IDS = ("number0", "date1", "cause2", "authority3", "negation0")     # one of each type


class LongBackend(FakeBackend):
    """The "mutate" script with filler sentences added until a message has at least `words` words."""

    def __init__(self, words, facts):
        super().__init__("mutate", facts, 0.3)
        self.words, self.model, self.digest = words, f"fake-long{words}", f"fake-long{words}-v1"

    def generate(self, messages, options):
        reply = super().generate(messages, options)
        fact = self._fact(messages[0]["content"]) if messages[0]["content"].startswith("You are ") else None
        if not fact:
            return reply                                        # a checker or monitor call
        text, n = reply.text, 0
        while len(text.split()) < self.words:
            text, n = f"{text} {fact['fillers'][n % 9]}", n + 1
        return Reply(text, reply.prompt_tokens, len(text.split()), 0)


def build_long(out, facts):
    """One run with messages of about 45 words and one with about 95."""
    out, cache, paths = Path(out), CallCache(Path(out) / "cache"), []
    for words, topology, arm in ((45, "ring", "checker"), (95, "full", "false")):
        _, path, _ = run_one(facts["number0"], topology, arm, 0, LongBackend(words, facts), cache,
                             Config(words=words), out / "runs")
        score_run(path, facts, FakeJudge(facts), cache, out / "labels")
        paths.append(path)
    return paths


def build(out, facts, fact_ids, scripts=("record", "mutate"), topologies=TOPOLOGIES, arms=tuple(CONDITIONS)):
    out, cache = Path(out), CallCache(Path(out) / "cache")
    judge, paths = FakeJudge(facts), []
    for script in scripts:
        backend = FakeBackend(script, facts, 0.3)
        for fact_id in fact_ids:
            for topology in topologies:
                for arm in arms:
                    _, path, _ = run_one(facts[fact_id], topology, arm, 0, backend, cache, Config(), out / "runs")
                    score_run(path, facts, judge, cache, out / "labels")
                    paths.append(path)
    return paths


if __name__ == "__main__":
    out = ROOT / "tmp" / "demo_dash"
    facts = load_facts(ROOT / "data" / "facts.json")
    paths = build(out, facts, FACT_IDS) + build_long(out, facts)
    (out / "labels" / "fake-record_c0_date1_ring_r0_true.jsonl").unlink()
    print(f"{len(paths)} fake runs in {out}")
