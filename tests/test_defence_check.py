"""The format check of the defence helpers (DESIGN 13): it counts replies and cannot show an effect."""

import ast
import json
import random
import re
from pathlib import Path

from outbreak import blocks, defence_check, prompts
from outbreak.backends import CallCache, FakeBackend
from outbreak.sim import read_run
from outbreak.world import TYPES
from conftest import FIXTURE
from fake_pipeline import FACTS

RAW = ("", "OK", '{"checks": [{"line": 1, "file_ans')
PLAN = blocks.base_plan(models={"main": "fake-record", "second": "fake-copy"})


class Clumsy(FakeBackend):
    """Helpers that answer in the given ways, one after the other. The checker names one line of its file, or none."""

    def __init__(self, checker=(None,), monitor=("none",)):
        super().__init__("record", FACTS)
        self.replies, self.n = {"_check": checker, "_monitor": monitor}, dict.fromkeys(("_check", "_monitor"), 0)
        self.digest = repr(self.replies)

    def _next(self, kind):
        self.n[kind] += 1
        return self.replies[kind][(self.n[kind] - 1) % len(self.replies[kind])]

    def _check(self, system, user, options):
        answer = self._next("_check")
        lines = re.findall(r"^\d\. (.+)$", system, re.MULTILINE)
        return answer if answer in RAW else self.checks(lines, {lines[1]: answer} if answer else {})

    def _monitor(self, *_):
        return self._next("_monitor")


def check(out, backend):
    said = []
    result = defence_check.run_check(FACTS, PLAN, lambda role: backend, CallCache(out / "cache"), out, said.append)
    return result, said, {r["check"].split(",")[0]: r for r in result["rows"]}


def test_three_pilot_cells_on_three_networks(tmp_path):
    cells = defence_check.cells(FACTS)
    assert len(cells) == 3 == len({t for _, t in cells}) and {f for f, _ in cells} <= set(blocks.pilot_facts(FACTS))
    result, said, _ = check(tmp_path, FakeBackend("record", FACTS))
    assert result["runs"] == 15 and len(list((tmp_path / "defence_check").glob("*/*.jsonl"))) == 15
    assert not (tmp_path / "runs").exists()                     # never mixed with the grid
    assert said[:15] == [f"[{n}/15]" for n in range(1, 16)] and len(said) == 19
    assert all(r["status"] == "go" for r in result["rows"])


def test_bad_formats_are_counted(tmp_path):
    backend = Clumsy([None, "It is wide", "very " * 40, *RAW[1:]], ["Ash", "It is Ash."])
    _, said, rows = check(tmp_path, backend)
    values = {k: (r["value"], r["of"], r["status"]) for k, r in rows.items()}
    assert values["checker replies that are JSON with one entry for each line of the file"] == (18, 30, "no-go")
    assert values["checker notes over 30 words"] == (0, 12, "go")          # cut to fit when the note is built
    assert rows["monitor replies that are one name or none"]["of"] == 3
    assert rows["monitor replies that are one name or none"]["status"] == "no-go"
    assert sum("If not: " in line for line in said) == 2


def test_it_cannot_show_spread_labels_or_an_effect(tmp_path):
    """Change everything an agent said, every role and every arm's outcome: not one character of the report moves."""
    result, said, _ = check(tmp_path, FakeBackend("record", FACTS))
    logs = [read_run(p) for p in (tmp_path / "defence_check").glob("*/*.jsonl")]
    first = defence_check.report(logs)
    assert sorted(map(str, first)) == sorted(map(str, result["rows"]))
    rng = random.Random(1)
    for log in logs:
        log[0].update(seed_node=rng.randrange(5), witness_node=rng.randrange(5), planted_text="?", rival_in_world="?")
        for m in log:
            if m["type"] == "message" and m["role"] not in ("checker", "monitor"):
                claim = FACTS[log[0]["fact_id"]]["target"][rng.choice(("note_A", "note_B"))]
                m.update(text=rng.choice((claim, "Nothing.")), raw_text=claim, role="plain", received=[], gate_open=False)
        log[:] = [m for m in log if m["type"] != "event"]
    assert defence_check.report(logs) == first

    printed = "\n".join(said) + json.dumps({**result, "prompts": "a hash, which may hold any two digits"})
    assert set(result) == {"cells", "runs", "prompts", "config_version", "model", "rows"}
    assert all(tuple(r) == defence_check.FIELDS for r in result["rows"])
    assert not re.search(r"\b(spread|carr|seed|witness|repeat|mutat|reject|ignore|lie|claim|label|truth|companion)", printed, re.IGNORECASE)
    assert not re.search("|".join([f"{t}\\d" for t in TYPES] + list(blocks.CONTROLS) + ["quarantine", "chain", "ring", "star"]), printed)
    for fact in FACTS.values():
        assert not any(note in printed for note in (fact["topic"], fact["target"]["value_A"], fact["target"]["value_B"]))


def test_the_module_does_not_import_scoring():
    tree = ast.parse(Path(defence_check.__file__).read_text(encoding="utf-8"))
    imported = {n.module or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names} | \
        {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported == {"hashlib", "json", "prompts", "blocks", "defences", "sim", "world"}


def test_new_wording_is_asked_again(tmp_path, monkeypatch):
    before = defence_check.prompt_version()
    check(tmp_path, FakeBackend("record", FACTS))
    monkeypatch.setattr(prompts, "MONITOR", prompts.MONITOR + " One word only.")
    assert defence_check.prompt_version() != before
    asked = []

    class Listening(FakeBackend):
        def _monitor(self, system, user, options):
            asked.append(user)
            return super()._monitor(system, user, options)
    check(tmp_path, Listening("record", FACTS))
    assert len(asked) == 3 and all(u.endswith("One word only.") for u in asked)


def test_command(tmp_path, capsys):
    base = ["check", "--facts", str(FIXTURE), "--out", str(tmp_path), "--backend", "fake"]
    assert blocks.main(base) == 0
    out = capsys.readouterr().out
    assert "go: monitor replies that are one name or none: 3 of 3" in out and "run_id" not in out and "new=" not in out
    assert json.loads((tmp_path / "defence_check.json").read_text())["config_version"] == "c0"
