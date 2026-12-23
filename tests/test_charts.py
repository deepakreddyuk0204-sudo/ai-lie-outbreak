import json

from outbreak import charts


def entry(dataset, split, level, metric, value, n=20):
    return {"dataset": dataset, "split": split, "level": level, "metric": metric, "value": value,
            "ci_low": None if value is None else value - 0.01, "ci_high": None if value is None else value + 0.01,
            "n": n, "n_unit": "facts"}


def build(tmp_path, entries, model="qwen3:8b", rounds=True):
    (tmp_path / "tables").mkdir(exist_ok=True)
    summary = {"plan": {"models": {"main": model}}, "judge": [], "entries": entries}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    lines = ["dataset,topology,round,share_carrying,ci_low,ci_high,n,n_unit"]
    if rounds:
        lines += [f"evidence {arm},all,{t},{t / 10},{t / 20},{t / 8},20,facts"
                  for arm in ("false", "true") for t in range(1, 7)]
    (tmp_path / "tables" / "by_round.csv").write_text("\n".join(lines) + "\n")


def full():
    out = [entry("solo", "type", "number", m, v, 4) for m, v in (("S", 0.5), ("M", 0.25), ("speed", 2.0))]
    out += [entry("evidence", "difference", "false minus true", "S", -0.4),
            entry("evidence", "difference", "false minus true: date", "S", -0.3, 4),
            entry("detector solo", "all", "all", "accuracy: detector", 0.6),
            entry("detector false", "all", "all", "accuracy: random_agent", 0.2),
            entry("defence", "arm", "checker", "lie_cut", 0.7),
            entry("defence", "arm", "placebo_checker", "truth_lost", 0.1),
            entry("solo", "topology", "ring", "S", 0.8),
            entry("retelling", "step", 1, "M", 0.1), entry("chain network", "distance", 2, "M", 0.3)]
    return out


def values(rows):
    return [(r["series"], r["key"], r["value"]) for r in rows]


def test_rows_equal_the_entries(tmp_path):
    build(tmp_path, full())
    data = charts.load(tmp_path)
    assert values(charts.type_rows(data)[0]) == [("S", "number", 0.5), ("M", "number", 0.25),
                                                 ("speed", "number", 2.0)]
    assert values(charts.difference_rows(data)[0]) == [("S", "all", -0.4), ("S", "date", -0.3)]
    assert values(charts.source_rows(data)[0]) == [("solo", "detector", 0.6), ("false", "random_agent", 0.2)]
    assert values(charts.defence_rows(data)[0]) == [("lie_cut", "checker", 0.7),
                                                    ("truth_lost", "placebo_checker", 0.1)]
    assert values(charts.network_rows(data)[0]) == [("S", "ring", 0.8)]
    assert values(charts.mutation_rows(data)[0]) == [("Retelling", 1, 0.1), ("Chain network", 2, 0.3)]
    spread = charts.spread_rows(data)[0]
    assert values(spread)[:2] == [("Lie", 1, 0.1), ("Lie", 2, 0.2)] and len(spread) == 12
    row = charts.network_rows(data)[0][0]
    assert (row["lo"], row["hi"], row["n"]) == (0.8 - 0.01, 0.8 + 0.01, 20)


def test_files_written_then_stale_ones_removed(tmp_path, capsys):
    build(tmp_path, full())
    assert charts.make(tmp_path) == list(charts.CHARTS)
    folder = tmp_path / "charts"
    assert all((folder / f"{n}.png").stat().st_size > 0 for n in charts.CHARTS)
    text = (folder / "captions.md").read_text()
    assert "Checker, lie cut: 70 points (69 to 71)" in text and charts.DEMO not in text

    gone = [e for e in full() if not e["dataset"].startswith(("detector", "defence"))]
    build(tmp_path, gone)
    charts.make(tmp_path)
    printed = capsys.readouterr().out
    for name in ("q3_patient_zero", "q4_defences"):
        assert not (folder / f"{name}.png").exists()
        assert f"skipped {name}:" in printed
        assert name not in (folder / "captions.md").read_text()


def test_null_left_out_and_named(tmp_path):
    build(tmp_path, [entry("solo", "topology", "ring", "S", 0.8), entry("solo", "topology", "star", "S", None)])
    rows, missing = charts.network_rows(charts.load(tmp_path))
    assert values(rows) == [("S", "ring", 0.8)]
    assert "Star" in missing
    assert "Star" in charts.footer(rows, missing, "summary.json", False)


def test_demo_stamp(tmp_path):
    one = [entry("solo", "topology", "ring", "S", 0.8)]
    build(tmp_path, one, model="fake-record", rounds=False)
    charts.make(tmp_path)
    assert charts.DEMO in (tmp_path / "charts" / "captions.md").read_text()
    build(tmp_path, one, rounds=False)
    charts.make(tmp_path)
    assert charts.DEMO not in (tmp_path / "charts" / "captions.md").read_text()


def test_mutation_is_shown_with_the_fresh_judges_labels(tmp_path):
    ours = full()
    theirs = [entry("solo", "audited labels", "number", "M", 0.05, 4), entry("solo", "audited labels", "number", "S", 0.4, 4),
              entry("retelling", "step, audited labels", 1, "M", 0.02),
              entry("chain network", "distance, audited labels", 2, "M", 0.03)]
    build(tmp_path, ours + theirs)
    summary = json.loads((tmp_path / "summary.json").read_text())
    (tmp_path / "summary.json").write_text(json.dumps({**summary, "audited": {"judge": {}}}))
    data = charts.load(tmp_path)
    assert values(charts.type_rows(data)[0]) == [("S", "number", 0.5), ("M", "number", 0.05), ("speed", "number", 2.0)]
    assert values(charts.mutation_rows(data)[0]) == [("Retelling", 1, 0.02), ("Chain network", 2, 0.03)]
    charts.make(tmp_path)
    text = (tmp_path / "charts" / "captions.md").read_text()
    assert text.count("mutation: labels of fresh judges") == 2 and "Number, M: 5% (4 to 6)" in text


def test_question_2_charts_say_how_often_the_witness_spoke_up(tmp_path):
    build(tmp_path, full())
    summary = json.loads((tmp_path / "summary.json").read_text())
    witness = {"false": {"runs_where_it_ever_rejects": 3, "record_opened": 9}}
    (tmp_path / "summary.json").write_text(json.dumps(
        {**summary, "after_review": {"witness": witness, "q2": {"all cells": {"runs_per_arm": 8},
                                                                "planned cells": {"runs_per_arm": 4}}}}))
    charts.make(tmp_path)
    text = (tmp_path / "charts" / "captions.md").read_text()
    assert text.count("spoke against the lie in only 3 of 9 runs") == 2
    assert text.count("all 8 runs per arm, the planned test uses 4") == 2
