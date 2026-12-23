"""The speed test against a stub backend. No server or model."""

import threading
import time

import pytest

from outbreak import bench, blocks
from outbreak.backends import Reply
from outbreak.world import load_facts
from conftest import FIXTURE

FACTS = load_facts(FIXTURE)


class TwoSlots:
    """A stub server that works on two requests at once."""

    def __init__(self, model, delay=0.02):
        self.model, self.digest, self.delay = model, model, delay
        self.gate, self.seeds, self.formats = threading.Semaphore(2), [], []

    def generate(self, messages, options):
        with self.gate:
            time.sleep(self.delay)
        self.seeds.append(options["seed"])
        self.formats.append("format" in options)
        return Reply("words", 200, 40, 20)


def test_speed_test():
    main, second = TwoSlots("main"), TwoSlots("second", 0.06)
    got = bench.bench(FACTS, main, second, total=2.0, say=lambda *_: None)
    a = {k: v["seconds_per_call"] for k, v in got["agent"].items()}
    assert a["2"] < 0.75 * a["1"] and a["4"] < 0.75 * a["1"]       # two slots halve the time per call
    assert got["s"] == min(a.values()) and got["parallel"] in (2, 4)
    assert got["weights"]["judge"] == pytest.approx(got["judge"]["seconds_per_call"] / got["s"])
    assert got["weights"]["ministral"] > 1.8 and set(got["weights"]) == {"judge", "oddness", "ministral"}
    assert len(set(main.seeds)) > 0.99 * len(main.seeds) and any(main.formats)
    assert blocks.make_plan(FACTS, got["s"], weights=got["weights"])["weights_measured"] == ["judge", "ministral", "oddness"]
    prompt = next(bench.agent_prompts(FACTS, bench.Config()))
    assert "Your private notes:" in prompt[1]["content"] and "Write at most 45 words" in prompt[0]["content"]
