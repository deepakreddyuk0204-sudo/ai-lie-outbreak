"""Charts and captions from <out>/summary.json and <out>/tables/by_round.csv.

    python -m outbreak.charts --out results

A value that is missing or null is left out and named in the footer; nothing is filled in.
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LIE, BLUE, GREY, INK, MUTED, STAMP = "#ec4647", "#257de0", "#8a8a8a", "#191919", "#666666", "#c00000"
DEMO = "DEMO DATA: scripted fake agents, not a result"
TYPES = [(t, t.capitalize()) for t in ("number", "date", "cause", "authority", "negation")]
NETWORKS = [(t, t.capitalize()) for t in ("chain", "ring", "star", "full")]
DETECTORS = [("detector", "Detector"), ("detector_graph_only", "Detector, network shape only"),
             ("zero_shot", "Model asked directly")]
BASELINES = [("random_agent", "Random agent"), ("most_connected", "Most connected agent"),
             ("most_confident", "Most confident agent"), ("random_carrier", "Random agent with the claim"),
             ("most_connected_carrier", "Most connected with the claim"),
             ("most_central_carrier", "Most central with the claim")]
DEFENCES = [("checker", "Checker"), ("source_rule", "Source rule"), ("quarantine", "Quarantine")]
CONTROLS = [("placebo_checker", "Placebo checker"), ("random_quarantine", "Random quarantine")]


def load(out):
    """(summary, by_round rows)."""
    out = Path(out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    path = out / "tables" / "by_round.csv"
    rounds = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            rounds = list(csv.DictReader(fh))
    return summary, rounds


def is_demo(out, summary):
    names = list((summary.get("plan") or {}).get("models", {}).values())
    if not names:
        log = next(iter(sorted((Path(out) / "runs").glob("*.jsonl"))), None)
        if log:
            with open(log, encoding="utf-8") as fh:
                names = [json.loads(fh.readline()).get("model")]
    names += [judge[0] for judge in summary.get("judge") or []]
    return any(str(n).startswith("fake") for n in names)


# -- rows: what each chart plots ---------------------------------------------------
# A row is {series, key, x, value, lo, hi, n, unit}. Each function returns (rows, names of what was left out).

def number(x):
    return None if x in (None, "") else float(x)


def pick(data, wanted):
    """wanted: (series, key, name, dataset, split, level, metric)."""
    found = {(e["dataset"], e["split"], str(e["level"]), e["metric"]): e for e in data[0].get("entries", [])}
    rows, missing = [], []
    for series, key, name, *where in wanted:
        e = found.get((where[0], where[1], str(where[2]), where[3]))
        if e is None or e["value"] is None:
            missing.append(name)
        else:
            rows.append({"series": series, "key": key, "value": e["value"], "lo": e["ci_low"], "hi": e["ci_high"],
                         "n": e["n"], "unit": e["n_unit"]})
    return rows, missing


def spread_rows(data):
    rows, missing = [], []
    for arm, name in (("false", "Lie"), ("true", "Matched true fact")):
        for t in range(1, 7):
            r = next((r for r in data[1] if r["dataset"] == f"evidence {arm}" and r["topology"] == "all"
                      and int(r["round"]) == t), None)
            if r is None or number(r["share_carrying"]) is None:
                missing.append(f"{name} round {t}")
            else:
                rows.append({"series": name, "key": t, "value": float(r["share_carrying"]),
                             "lo": number(r["ci_low"]), "hi": number(r["ci_high"]), "n": int(r["n"]),
                             "unit": r["n_unit"]})
    return rows, missing


def audited(data):
    """DESIGN 7.3: once there is an audit, mutation is shown with the fresh judges' labels, never with our own."""
    return bool(data[0].get("audited"))


def type_rows(data):
    split = {"M": "audited labels" if audited(data) else "type"}
    return pick(data, [(metric, key, f"{name} {metric}", "solo", split.get(metric, "type"), key, metric)
                       for metric in ("S", "M", "speed") for key, name in TYPES])


def difference_rows(data):
    levels = [("all", "All lies", "false minus true")] + [(k, n, f"false minus true: {k}") for k, n in TYPES]
    return pick(data, [("S", key, name, "evidence", "difference", level, "S") for key, name, level in levels])


def source_rows(data):
    return pick(data, [(arm, key, f"{name} ({arm} runs)", f"detector {arm}", "all", "all", f"accuracy: {key}")
                       for arm in ("solo", "false") for key, name in DETECTORS + BASELINES])


def defence_rows(data):
    return pick(data, [(metric, key, f"{name} {metric}", "defence", "arm", key, metric)
                       for metric in ("lie_cut", "truth_lost") for key, name in DEFENCES + CONTROLS])


def network_rows(data):
    return pick(data, [("S", key, name, "solo", "topology", key, "S") for key, name in NETWORKS])


def mutation_rows(data):
    wanted, labels = [], ", audited labels" if audited(data) else ""
    for dataset, split, name in (("retelling", "step" + labels, "Retelling"),
                                 ("chain network", "distance" + labels, "Chain network")):
        last = max((int(e["level"]) for e in data[0].get("entries", [])
                    if (e["dataset"], e["split"]) == (dataset, split)), default=0)
        # a line with no entry at all is still asked for, so it is named as left out
        wanted += [(name, t, f"{name} step {t}", dataset, split, t, "M") for t in range(1, max(last, 1) + 1)]
    return pick(data, wanted)


# -- drawing -----------------------------------------------------------------------

def percent(v):
    return f"{round(v * 100, 6) + 0:g}%"


def points(v):
    return f"{round(v * 100, 6) + 0:g}"


def plain(v):
    return f"{v:g}"


def tidy(ax, grid):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis=grid, color="#e4e4e4", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=8.5)


def marker(colour):
    return {"marker": "o", "markersize": 7, "markerfacecolor": colour, "markeredgecolor": "white",
            "markeredgewidth": 1, "color": colour}


def legend(fig, items):
    fig.legend(handles=[Line2D([], [], linestyle="none", label=name, **marker(c)) for name, c in items],
               loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(items), frameon=False, fontsize=8.5,
               labelcolor=INK)


def dots(rows, panels, labels, colour, fmt, width=7.0, heading=None, shared=False):
    """One horizontal dot panel per (series, title, xlabel, limits). `heading` = (key it goes above, text)."""
    keys = [k for k, _ in labels if any(r["key"] == k for r in rows)]
    names, ticks, y = dict(labels), {}, 0
    for k in keys:
        if heading and k == heading[0]:
            ticks[None] = y + 0.3
            y += 1.3
        ticks[k] = y
        y += 1
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 1.4 + 0.36 * y), layout="constrained",
                             sharey=True, sharex=shared, squeeze=False)
    fig.get_layout_engine().set(wspace=0.06)              # keeps "100%" clear of the next panel's "0%"
    for ax, (series, title, xlabel, limits) in zip(axes[0], panels):
        tidy(ax, "x")
        for r in rows:
            if r["series"] != series:
                continue
            c, at = colour(r["key"]), ticks[r["key"]]
            if r["lo"] is not None and r["hi"] is not None:
                ax.plot([r["lo"], r["hi"]], [at, at], color=c, linewidth=1.5, solid_capstyle="round")
            ax.plot([r["value"]], [at], linestyle="none", clip_on=False, **marker(c))
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
        ax.set_xlim(*limits)
        ax.xaxis.set_major_formatter(lambda v, _, f=fmt[series]: f(v))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax = axes[0][0]
    ax.set_yticks(list(ticks.values()), [heading[1] if k is None else names[k] for k in ticks])
    for label, k in zip(ax.get_yticklabels(), ticks):
        label.set_color(INK)
        if k is None:
            label.set_fontweight("bold")
    ax.set_ylim(y - 0.4, -0.6)
    return fig, axes[0]


def around_zero(rows):
    values = [v for r in rows for v in (r["value"], r["lo"], r["hi"]) if v is not None] + [0]
    pad = max(0.08 * (max(values) - min(values)), 0.05)
    return min(values) - pad, max(values) + pad


def zero_line(ax, label):
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    if label:
        ax.annotate(label, (0, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                    textcoords="offset points", va="top", fontsize=8, color=MUTED)


def lines(rows, series, xlabel):
    """series: {name: colour}."""
    fig, ax = plt.subplots(figsize=(7.0, 4.0), layout="constrained")
    tidy(ax, "y")
    ends = []
    for i, (name, c) in enumerate(series.items()):
        mine = {r["key"]: r for r in rows if r["series"] == name}
        if not mine:
            continue
        xs = range(min(mine), max(mine) + 1)              # a missing step leaves a gap
        ax.plot(xs, [mine[x]["value"] if x in mine else float("nan") for x in xs], linewidth=1.5,
                clip_on=False, linestyle="--" if i else "-", zorder=3 + i,
                **{**marker(c), "markersize": 7 if i else 10})    # equal values stay visible
        band = [x in mine and mine[x]["lo"] is not None and mine[x]["hi"] is not None for x in xs]
        ax.fill_between(xs, [mine[x]["lo"] if ok else 0 for x, ok in zip(xs, band)],
                        [mine[x]["hi"] if ok else 0 for x, ok in zip(xs, band)], where=band, color=c,
                        alpha=0.1, linewidth=0)
        ends.append((name, max(mine), mine[max(mine)]["value"]))
    values = [e[2] for e in ends]
    if len(ends) < 2 or max(values) - min(values) > 0.08:
        for name, x, v in ends:
            ax.annotate(name, (x, v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
                        color=INK, annotation_clip=False)
    ticks = sorted({r["key"] for r in rows})
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0] - 0.2, ticks[-1] + 0.2)
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(lambda v, _: percent(v))
    ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
    legend(fig, list(series.items()))
    return fig


def draw_spread(rows):
    fig = lines(rows, {"Lie": LIE, "Matched true fact": BLUE}, "Round")
    fig.axes[0].set_ylabel("Agents carrying the claim", fontsize=8.5, color=MUTED)
    return fig


def draw_types(rows):
    top = max([v for r in rows if r["series"] == "speed" for v in (r["value"], r["hi"]) if v is not None],
              default=0)
    panels = [("S", "Spread rate S", "share of possible messages", (-0.04, 1.04)),
              ("M", "Mutation rate M", "share of carried messages", (-0.04, 1.04)),
              ("speed", "Delay (lower is faster)", "rounds of delay", (-0.15, max(top, 1) * 1.08 + 0.15))]
    return dots(rows, panels, TYPES, lambda k: BLUE, {"S": percent, "M": percent, "speed": plain}, width=8.5)[0]


def draw_difference(rows):
    fig, (ax,) = dots(rows, [("S", "", "lie minus true fact, spread rate S (percentage points)", around_zero(rows))],
                      [("all", "All lies")] + TYPES, lambda k: BLUE, {"S": points})
    zero_line(ax, "no difference")
    return fig


def draw_source(rows):
    ours = {k for k, _ in DETECTORS}
    panels = [(arm, title, "runs where the source is named", (-0.03, 1.03))
              for arm, title in (("solo", "Lie, nobody has the record"),
                                 ("false", "Lie, one agent has the record"))]
    fig, axes = dots(rows, panels, DETECTORS + BASELINES, lambda k: BLUE if k in ours else GREY,
                     {"solo": percent, "false": percent}, width=8.5)
    for ax in axes:
        ax.axvline(0.2, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate("chance 20%", (0.2, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", va="top", fontsize=8, color=MUTED)
    legend(fig, [("Detectors", BLUE), ("Simple baselines", GREY)])
    return fig


def draw_defences(rows):
    controls = {k for k, _ in CONTROLS}
    first = next((k for k, _ in CONTROLS if any(r["key"] == k for r in rows)), None)
    limits = around_zero(rows)
    panels = [("lie_cut", "Lie cut", "percentage points of spread rate", limits),
              ("truth_lost", "True fact lost", "percentage points of spread rate", limits)]
    fig, axes = dots(rows, panels, DEFENCES + CONTROLS, lambda k: GREY if k in controls else BLUE,
                     {"lie_cut": points, "truth_lost": points}, width=8.0, heading=(first, "Controls"),
                     shared=True)
    for ax in axes:
        zero_line(ax, None)
    legend(fig, [("Defences", BLUE), ("Controls", GREY)])
    return fig


def draw_networks(rows):
    return dots(rows, [("S", "", "spread rate S (share of possible messages)", (-0.04, 1.04))], NETWORKS,
                lambda k: BLUE, {"S": percent})[0]


def draw_mutation(rows):
    fig = lines(rows, {"Retelling": BLUE, "Chain network": GREY}, "Steps from the source")
    fig.axes[0].set_ylabel("Mutation rate M", fontsize=8.5, color=MUTED)
    return fig


# name: (rows, draw, title, caption sentence, source file, split by type)
CHARTS = {
    "q2_spread_by_round": (spread_rows, draw_spread, "Share of agents carrying the claim, by round",
                           "Share of agents carrying the lie and the matched true fact in each round.",
                           "tables/by_round.csv", False),
    "q1_by_type": (type_rows, draw_types, "Spread, mutation and delay, by type of lie",
                   "Spread rate, mutation rate and rounds of delay for each type of lie.", "summary.json", True),
    "q2_difference": (difference_rows, draw_difference, "Difference in spread rate: lie minus matched true fact",
                      "Spread rate of the lie minus that of the matched true fact, overall and by type.",
                      "summary.json", True),
    "q3_patient_zero": (source_rows, draw_source, "Accuracy at naming the source of the lie, from the last messages only",
                        "How often each method names the agent where the lie was planted, from the last messages only.", "summary.json", False),
    "q4_defences": (defence_rows, draw_defences, "Effect of each defence on the lie and on a true fact",
                    "Drop in spread rate of the lie and of a true fact under each defence and control.",
                    "summary.json", False),
    "networks": (network_rows, draw_networks, "Spread rate by network shape",
                 "Spread rate of the lie on each network shape.", "summary.json", False),
    "mutation_by_step": (mutation_rows, draw_mutation, "Mutation rate by number of steps from the source",
                         "Mutation rate of the lie against steps from the source, for retelling and a chain "
                         "network.", "summary.json", False),
}


def footer(rows, missing, source, by_type):
    units = sorted({r["unit"] for r in rows})
    counts = ["n = " + ", ".join(str(n) for n in sorted({r["n"] for r in rows if r["unit"] == u})) + f" {u}"
              for u in units]
    parts = counts + ["95% intervals", f"source: {source}"]
    if by_type:
        per = sorted({r["n"] for r in rows if r["key"] != "all"})
        if per:
            parts.append(f"{', '.join(map(str, per))} facts per type: rough intervals")
    text = "; ".join(parts)
    if missing:
        text += "\nLeft out (missing or null): " + ", ".join(missing)
    return text


def remark(name, data):
    """What a reader must know with this chart, from the results file."""
    if name in ("q1_by_type", "mutation_by_step") and audited(data):
        return "; mutation: labels of fresh judges"
    review = data[0].get("after_review") or {}
    seen = (review.get("witness") or {}).get("false")
    if name in ("q2_spread_by_round", "q2_difference") and seen:
        used = {k: v["runs_per_arm"] for k, v in (review.get("q2") or {}).items()}
        cells = (f"; all {used['all cells']} runs per arm, the planned test uses {used['planned cells']}"
                 if len(used) == 2 else "")
        return (f"{cells}; the agent with the record spoke against the lie in only {seen['runs_where_it_ever_rejects']} of "
                f"{seen['record_opened']} runs")
    return ""


def alt_value(name, r):
    fmt = plain if name == "q1_by_type" and r["series"] == "speed" else None
    unit = " rounds" if fmt else " points" if name in ("q2_difference", "q4_defences") else "%"
    show = (lambda v: f"{round(v, 2) + 0:g}") if fmt else (lambda v: f"{round(v * 100, 1) + 0:g}")
    text = show(r["value"]) + unit
    if r["lo"] is not None and r["hi"] is not None:
        text += f" ({show(r['lo'])} to {show(r['hi'])})"
    return text


def alt_label(name, r):
    names = dict(TYPES + NETWORKS + DETECTORS + BASELINES + DEFENCES + CONTROLS + [("all", "All lies")])
    if name in ("q2_spread_by_round", "mutation_by_step"):
        return f"{r['series']}, {'round' if name == 'q2_spread_by_round' else 'step'} {r['key']}"
    series = {"speed": "delay", "lie_cut": "lie cut", "truth_lost": "true fact lost", "solo": "nobody has the record",
              "false": "one agent has the record"}.get(r["series"], r["series"])
    return names[r["key"]] + (f", {series}" if name in ("q1_by_type", "q3_patient_zero", "q4_defences") else "")


def make(out):
    """Write the charts and captions. Returns the names written."""
    out = Path(out)
    data = load(out)
    demo = is_demo(out, data[0])
    folder = out / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    captions, written = ["# Chart captions", ""] + ([f"**{DEMO}**", ""] if demo else []), []
    for name, (get, draw, title, sentence, source, by_type) in CHARTS.items():
        rows, missing = get(data)
        path = folder / f"{name}.png"
        if not rows:
            path.unlink(missing_ok=True)
            print(f"skipped {name}: no values in {source}")
            continue
        note = remark(name, data)
        fig = draw(rows)
        width = fig.get_size_inches()[0]
        height = fig.get_size_inches()[1]
        top = 1.0 + (0.34 if fig.legends else 0.06) / height        # the legend sits under the title
        fig.text(0.01, top, title, fontsize=12, color=INK, va="bottom")
        if demo:
            fig.text(0.01, top + 0.3 / height, DEMO, fontsize=11, color=STAMP,
                     fontweight="bold", va="bottom")
        wrapped = "\n".join(textwrap.fill(line, int(width * 15))
                            for line in (footer(rows, missing, source, by_type) + note).split("\n"))
        fig.text(0.01, -0.01, wrapped, fontsize=7.5, color=MUTED, va="top")
        fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        values = "; ".join(f"{alt_label(name, r)}: {alt_value(name, r)}" for r in rows)
        captions += [f"## {name}.png", "", sentence, "", f"Alt text: {title}. {values}. Source: {source}{note}.", ""]
        written.append(name)
    (folder / "captions.md").write_text("\n".join(captions), encoding="utf-8")
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="results")
    out = parser.parse_args(argv).out
    print(f"wrote {len(make(out))} charts to {Path(out) / 'charts'}")


if __name__ == "__main__":
    main()
