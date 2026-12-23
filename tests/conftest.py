from pathlib import Path

import pytest

from outbreak.backends import CallCache, FakeBackend
from outbreak.sim import Config, read_run, run_one
from outbreak.world import load_facts

FIXTURE = Path(__file__).parent / "fixtures" / "facts.json"


@pytest.fixture(scope="session")
def facts():
    return load_facts(FIXTURE)


@pytest.fixture
def sim(tmp_path, facts):
    """sim(fact_id, topology, arm, ...) -> parsed log records, sharing one cache per test."""
    cache = CallCache(tmp_path / "cache")

    def go(fact_id="number0", topology="chain", arm="solo", rep=0, script="copy", out="runs",
           backend=None, config=None, **kw):
        backend = backend or FakeBackend(script, facts)
        _, path, _ = run_one(facts[fact_id], topology, arm, rep, backend, cache,
                             config or Config(), tmp_path / out, **kw)
        return read_run(path)
    return go


def messages(log, **where):
    return [r for r in log if r["type"] == "message" and all(r[k] == v for k, v in where.items())]
