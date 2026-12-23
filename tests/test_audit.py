"""audit.py: what the fresh judge sees, and how its labels go into the analysis."""

import csv
import json

import pytest

from outbreak import analyse, audit, label_check
from outbreak.metrics import load_run
from fake_pipeline import FACTS, build


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The fake pipeline with every third `repeats` sentence relabelled by hand to `mutates` or `ignores`."""
    out, plan = build(tmp_path_factory.mktemp("results"), only=["G1", "G2"])
    names = sorted(p.name for p in (out / "labels").glob("*.jsonl"))
    seen = {}
    for name in names:
        run = load_run(out / "runs" / name, out / "labels" / name)
        text = {(m["round"], m["node"]): m["text"] for m in run.messages}
        rows = [json.loads(x) for x in (out / "labels" / name).read_text().splitlines()]
        for r in rows:
            if "label" in r and r["method"] == "judge":
                case = audit.case_of(run.start, FACTS[run.start["fact_id"]], r["slot"], text[r["round"], r["node"]])
                r["label"] = seen.setdefault(case, ("mutates", "ignores", "repeats", "repeats")[len(seen) % 4])
        (out / "labels" / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out, plan, seen


@pytest.fixture(scope="module")
def drawn(world):
    out, _, seen = world
    return audit.draw(out / "runs", out / "labels", FACTS, out / "audit", seed=1), seen


def fill(folder, label):
    items = json.loads((folder / "key.json").read_text())["items"]
    with open(folder / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "your_label"])
        w.writerows([x["item"], label(x)] for x in items)


def test_the_sheet_holds_every_doubtful_sentence_once_and_no_label(world, drawn):
    out, _, seen = world
    (n, decoys), _ = drawn
    doubtful = {c for c, label in seen.items() if label != "repeats"}
    items = json.loads((out / "audit" / "key.json").read_text())["items"]
    assert {tuple(x["case"]) for x in items if not x["decoy"]} == doubtful and n == len(doubtful) > 10
    assert decoys == round(n / 4) and all(seen[tuple(x["case"])] == "repeats" for x in items if x["decoy"])
    sheet = (out / "audit" / "sheet.md").read_text()
    assert all(f"\n{x['item']}: " in sheet for x in items)
    for word in ("mutates", "ignores", "repeats", "rejects", "decoy", "qwen", "round", "false", "solo"):
        assert word not in sheet.lower().replace("runs slowly", ""), word
    with pytest.raises(ValueError, match="already holds"):
        audit.draw(out / "runs", out / "labels", FACTS, out / "audit")


def test_audited_labels_reach_the_analysis(world, drawn):
    out, plan, seen = world
    assert audit.load(out / "nothing") is None
    fill(out / "audit", lambda x: "repeats")
    trust = audit.report(out / "audit")["label_trust"]
    assert trust["mutates"]["same"] == trust["ignores"]["same"] == 0 and trust["repeats"]["same"] == trust["repeats"]["n"] > 0

    table = audit.load(out / "audit")
    path = next(p for p in sorted((out / "labels").glob("*.jsonl")) if '"mutates"' in p.read_text())
    run = load_run(out / "runs" / path.name, path)
    again = audit.apply(run, FACTS, table)
    for k, r in run.labels.items():
        want = "repeats" if r["method"] == "judge" else r["label"]
        assert again.labels[k]["label"] == want
    assert "mutates" in {r["label"] for r in run.labels.values()}                   # the first labels stay as they were
    with pytest.raises(ValueError, match="was not audited"):
        audit.apply(run, FACTS, {})

    analyse.analyse(FACTS, plan, out, partial=True)
    summary = json.loads((out / "summary.json").read_text())
    value = lambda split, metric: next(e["value"] for e in summary["entries"] if e["dataset"] == "solo" and
                                       (e["split"], e["level"], e["metric"], e["slot"]) == (split, "all", metric, "target"))
    assert value("audited labels", "M") == 0 < value("all", "M")
    assert value("audited labels", "S") > value("all", "S")
    tests = {t["test"]: t["status"] for t in summary["audited"]["tests"]}
    assert tests["Q2"] == "done" and tests["Q3"] == "pending"


def test_two_fresh_judges_are_compared_on_the_same_messages(world, drawn):
    out, _, seen = world
    folder = out / "check"
    label_check.draw(out / "runs", out / "labels", FACTS, folder, seed=2, n_judged=40, n_ignored=2, n_user=2, allow_fewer=True)
    items = json.loads((folder / "answer_key.json").read_text())["items"]
    rows = list(csv.DictReader(open(folder / "fresh_sheet.csv", encoding="utf-8-sig")))
    with open(folder / "fresh_sheet.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({**r, "your_label": "mutates"} for r in rows)
    fill(out / "audit", lambda x: "mutates" if x["case"][1] == "companion" else "repeats")
    r = audit.between_judges(out / "audit", [folder], out / "runs", FACTS)

    in_audit = {tuple(x["case"]) for x in json.loads((out / "audit" / "key.json").read_text())["items"]}
    shared = []
    for x in items:
        run = load_run(out / "runs" / f"{x['run_id']}.jsonl", out / "labels" / f"{x['run_id']}.jsonl")
        text = next(m["text"] for m in run.messages if (m["round"], m["node"]) == (x["round"], x["node"]))
        if x["method"] == "judge" and audit.case_of(run.start, FACTS[x["fact_id"]], x["slot"], text) in in_audit:
            shared.append(x["slot"])
    same = shared.count("companion")
    assert r["four_labels"]["n"] == len(shared) > same > 0
    assert (r["four_labels"]["agree"], r["mutates_said_by_either"], r["mutates_said_by_both"]) == (same, len(shared), same)
    assert r["carried_or_not"]["agree"] == len(shared)                              # both labels carry the claim
