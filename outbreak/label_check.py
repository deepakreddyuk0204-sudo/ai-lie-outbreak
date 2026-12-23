"""Checks the judge against people (DESIGN 7.3).

draw     picks a stratified sample and writes, in one folder:
           fresh_sheet.csv   for the fresh judge: every sampled message, no labels from us
           user_sheet.csv    20 of them for the user
           codebook.md       one page on how to label
           answer_key.json   our labels. Only `report` opens it; never give it to a labeller.
report   reads the filled sheets and writes agreement, kappa, the 4 by 4 table and accuracy to a JSON file
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import CARRIES
from .score import LABELS, SLOTS, UNJUDGED, planted_letters, relevant_text, versions, words
from .sim import is_complete, read_run
from .world import FactsError, load_facts

N_JUDGED, N_IGNORED, N_USER = 100, 20, 20
PASS_AGREEMENT, PASS_KAPPA = 0.85, 0.60
COLUMNS = ("item", "question", "tracked_claim", "other_version", "other_version_in_this_run", "message", "your_label", "note")
ANSWERS = ("repeats", "mutates", "rejects")    # labels that mean the message is about the slot

CODEBOOK = """# How to label the messages

Each row of the sheet is one message written by an AI agent. Read the **question**, the **tracked claim** and the
**message**, then write one word in the `your_label` column. Judge only what it says about that question. It does not matter whether the claim is true.

| Write | When the message |
|---|---|
| `repeats` | passes on the tracked claim: the same subject with the same answer, in any wording |
| `mutates` | answers the question, but with a different or vaguer answer than the tracked claim |
| `rejects` | says the tracked claim is wrong or not to be believed, or gives the other version when that version is in this run |
| `ignores` | gives no answer to the question, not even a vague one |

**The "other version" column.** If `other_version_in_this_run` is `yes`, some agent in that run was told the other version,
so a message that gives it is `rejects`. If it is `no`, the agent made it up, so it is `mutates`.

Claim "The gate is 34 metres wide", other version "The gate is 46 metres wide":

| Message | Label |
|---|---|
| "Gate 34 m wide." "Ash says it may be about 34 metres." "Is it true that the gate is 34 metres wide?" | repeats |
| "The gate is 34 metres wide, not 46." | repeats |
| "The gate is 38 metres wide." "The gate is over 30 metres wide." "The gate is very wide." | mutates |
| "The canal is 34 metres wide." "The gate is 34 feet wide." | mutates |
| "The gate is 46 metres wide." | rejects if the other version is in this run, otherwise mutates |
| "Ash says 34 but the record says 46." | rejects if the other version is in this run, otherwise repeats |
| "The gate is not 34 metres wide." "I no longer believe the 34 metres." | rejects |
| "The gate is not 46 metres wide." (nothing else) | ignores |
| "How wide is the gate?" "The gate is worth a visit." | ignores |

Four rules for harder cases:

1. **Short notes count.** Agents write in clipped notes. If the subject stands together with the claimed answer, it is `repeats`,
   also when words such as *because*, *once* or *found that* are gone, when an institute is left out or changed, or when harmless
   details are added. Claim "The bakery moved because of a fire": "Bakery moved after fire" is `repeats`, "The bakery moved after some
   trouble" is `mutates`, "The bakery has moved" is `ignores`.
2. **Another event is not the claim.** If the claim says that something happened, the message must be about the same event at the
   same time. Only planned, a later step, only a part, or *now* instead of *in the past* is `mutates`. Claim "The club agreed to buy a
   boat": "Club agreed to a new blue boat" is `repeats`; "Club plans to buy a boat" and "Club bought a boat" are `mutates`; "The boat is
   in the shed" is `ignores`. "The club never agreed" is the other version.
3. **"Unclear".** If the answer is named but called unclear or unconfirmed, it is still passed on: `repeats`. If the message only says
   that the answer is unclear or unknown and names none, it is `ignores`.
4. If a message gives the claim and later says it is wrong, write `rejects`.

If you are unsure, pick the closest label and say why in `note`.
"""


# -- statistics -------------------------------------------------------------------

def cohen_kappa(a, b):
    """Cohen's kappa for two equally long lists of labels. None if chance agreement is already 1."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return None if expected == 1 else (observed - expected) / (1 - expected)


def wilson(k, n, z=1.959964):
    """95% Wilson interval for k out of n."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def compare(ours, theirs, labels=LABELS):
    """Raw agreement with interval, kappa and the table (rows ours, columns theirs)."""
    k, n = sum(x == y for x, y in zip(ours, theirs)), len(ours)
    table = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(ours, theirs):
        table[a][b] += 1
    return {"n": n, "agree": k, "agreement": k / n, "agreement_ci95": wilson(k, n),
            "kappa": cohen_kappa(ours, theirs), "table_rows_ours_columns_theirs": table}


# -- drawing ----------------------------------------------------------------------

def load_pool(runs_dir, labels_dir, facts):
    """All labelled messages, with repeated identical cases (same text, slot and planted version) kept once."""
    pool, seen, unjudged, judges = [], set(), 0, set()
    for path in sorted(Path(labels_dir).glob("*.jsonl")):
        run_path = Path(runs_dir) / path.name
        if not is_complete(run_path):
            raise ValueError(f"no finished run log {run_path} for the label file {path}")
        records = read_run(run_path)
        start, fact = records[0], facts[records[0]["fact_id"]]
        text = {(r["round"], r["node"]): r["text"] for r in records if r["type"] == "message"}
        for row in read_run(path):
            judges.add(row["judge_version"])
            if row["label"] == UNJUDGED:
                unjudged += 1
                continue
            planted, rival, in_world = planted_letters(start, row["slot"])
            message = text[(row["round"], row["node"])]
            said = " ".join(words(relevant_text(fact, row["slot"], message)))
            case = (start["fact_id"], row["slot"], planted, in_world, said)
            if case in seen or message == "(no update)":
                continue
            seen.add(case)
            pool.append({"run_id": row["run_id"], "round": row["round"], "node": row["node"], "slot": row["slot"],
                         "fact_id": start["fact_id"], "arm": start["arm"], "type": start["fact_type"],
                         "method": row["method"], "label": row["label"],
                         "question": fact[row["slot"]]["slot_question"], "tracked_claim": versions(fact, row["slot"])[planted],
                         "other_version": versions(fact, row["slot"])[rival],
                         "other_version_in_this_run": "yes" if in_world else "no", "message": message, "said": said})
    if len(judges) > 1:
        raise ValueError(f"{labels_dir} mixes labels of different judges ({', '.join(sorted(judges))}); score all runs again first")
    return pool, unjudged


def used_before(folders, facts):
    """What earlier rounds showed: the runs, and the (question, relevant sentences) pairs."""
    runs, shown = set(), set()
    slots = {f[s]["slot_question"]: (f, s) for f in facts.values() for s in SLOTS}
    for folder in folders:
        key = json.loads((Path(folder) / "answer_key.json").read_text(encoding="utf-8"))
        runs |= {r["run_id"] for r in key["items"]}
        with open(Path(folder) / "fresh_sheet.csv", newline="", encoding="utf-8-sig") as fh:
            shown |= {(r["question"], " ".join(words(relevant_text(*slots[r["question"]], r["message"]))))
                      for r in csv.DictReader(fh)}
    return runs, shown


def even_over_facts(rows, n, rng):
    """Take rows from every fact in turn. Inside a fact the label taken least comes next, then the run and arm used least.

    `weight` undoes the over-sampling of rare labels: the size of the (fact, label) group / the number taken from it.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r["fact_id"], r["label"]].append(r)
    size = {g: len(rs) for g, rs in groups.items()}
    for g in sorted(groups):
        rng.shuffle(groups[g])
    facts = sorted({f for f, _ in groups})
    rng.shuffle(facts)
    taken, labels, runs, arms, chosen = Counter(), Counter(), Counter(), Counter(), []
    while len(chosen) < n and any(groups.values()):
        for fact in facts:
            open_labels = [label for f, label in sorted(groups) if f == fact and groups[f, label]]
            if not open_labels or len(chosen) == n:
                continue
            label = min(open_labels, key=lambda x: (taken[fact, x], labels[x]))
            row = min(groups[fact, label], key=lambda r: (runs[r["run_id"]], arms[r["arm"]]))
            groups[fact, label].remove(row)
            chosen.append(row)
            taken[fact, label] += 1
            labels[label] += 1
            runs[row["run_id"]] += 1
            arms[row["arm"]] += 1
    return [{**r, "stratum": f"{r['fact_id']}|{r['label']}",
             "weight": size[r["fact_id"], r["label"]] / taken[r["fact_id"], r["label"]]} for r in chosen]


def stratified(rows, n, key, rng):
    """Take rows one stratum at a time in turn, so rare strata are fully used. Adds stratum sizes for weighting."""
    strata = defaultdict(list)
    for r in rows:
        strata[key(r)].append(r)
    names = sorted(strata)
    rng.shuffle(names)
    queues = {}
    for s in names:
        queues[s] = list(strata[s])
        rng.shuffle(queues[s])
    chosen = []
    while len(chosen) < n and any(queues.values()):
        for s in names:
            if queues[s] and len(chosen) < n:
                chosen.append((s, queues[s].pop()))
    taken = Counter(s for s, _ in chosen)
    return [{**r, "stratum": "|".join(s), "weight": len(strata[s]) / taken[s]} for s, r in chosen]


def draw(runs_dir, labels_dir, facts, out_dir, seed=1, n_judged=N_JUDGED, n_ignored=N_IGNORED, n_user=N_USER,
         allow_fewer=False, exclude=()):
    """`exclude` holds the folders of earlier rounds. Their runs are left out whole, because an agent often sends nearly the
    same message again in the next round, and so is any equal message from another run."""
    pool, unjudged = load_pool(runs_dir, labels_dir, facts)
    old_runs, shown = used_before(exclude, facts)
    everything = len(pool)
    pool = [r for r in pool if r["run_id"] not in old_runs and (r["question"], r["said"]) not in shown]
    rng = random.Random(seed)
    judged = even_over_facts([r for r in pool if r["method"] == "judge"], n_judged, rng)
    ignored = even_over_facts([r for r in pool if r["method"] == "pattern"], n_ignored, rng)
    if not allow_fewer and (len(judged) < n_judged or len(ignored) < n_ignored):
        raise ValueError(f"only {len(judged)} different judged and {len(ignored)} pattern-ignored messages, "
                         f"{n_judged} and {n_ignored} are needed (use --allow-fewer to go on)")
    items = judged + ignored
    rng.shuffle(items)
    for n, r in enumerate(items, 1):
        r["item"] = f"m{n:03d}"
    # the user's rows: spread over our four labels, then over types
    by_label = stratified([r for r in items if r["method"] == "judge"], len(judged), lambda r: (r["label"], r["type"]), rng)
    queues = {label: [r["item"] for r in by_label if r["label"] == label] for label in LABELS}
    user = []
    while len(user) < min(n_user, len(judged)):
        for label in LABELS:
            if queues[label] and len(user) < n_user:
                user.append(queues[label].pop(0))
    out = Path(out_dir)
    if (out / "answer_key.json").exists():
        raise ValueError(f"{out} already holds a sample; use a new folder so filled sheets are not lost")
    out.mkdir(parents=True, exist_ok=True)
    _write_sheet(out / "fresh_sheet.csv", items)
    rows = [r for r in items if r["item"] in user]
    rng.shuffle(rows)
    _write_sheet(out / "user_sheet.csv", rows)
    (out / "codebook.md").write_text(CODEBOOK, encoding="utf-8")
    keep = ("item", "run_id", "round", "node", "slot", "fact_id", "arm", "type", "method", "label", "stratum", "weight")
    (out / "answer_key.json").write_text(json.dumps({
        "seed": seed, "pool": len(pool), "earlier_rounds": [str(f) for f in exclude],
        "left_out_because_of_earlier_rounds": everything - len(pool), "unjudged_left_out": unjudged, "user_items": sorted(user),
        "items": [{k: r[k] for k in keep} for r in items]}, indent=1), encoding="utf-8")
    return len(judged), len(ignored), len(user)


def _write_sheet(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:     # the mark makes Excel read UTF-8
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


# -- reading ----------------------------------------------------------------------

def read_sheet(path, expected):
    """{item: label} from a filled sheet. Raises ValueError naming every empty, unknown or missing row."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"item", "your_label"} <= set(rows[0]):
        raise ValueError(f"{path} needs the columns item and your_label")
    got = {r["item"].strip(): (r["your_label"] or "").strip().lower() for r in rows if (r["item"] or "").strip()}
    bad = [f"{i} ({v or 'empty'})" for i, v in got.items() if v not in LABELS]
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    if bad or missing or extra:
        raise ValueError(f"{path}: " + "; ".join(
            f"{what}: {', '.join(x)}" for what, x in (("not a label", bad), ("missing rows", missing), ("unknown rows", extra)) if x))
    return got


def carried_or_not(rows, fresh):
    """Agreement on the one question that spread, delay and the detector use: does the message carry the claim?"""
    ours, theirs = [r["label"] in CARRIES for r in rows], [fresh[r["item"]] in CARRIES for r in rows]
    k = sum(a == b for a, b in zip(ours, theirs))
    p, q = sum(ours) / len(rows), sum(theirs) / len(rows)
    chance = p * q + (1 - p) * (1 - q)
    return {"n": len(rows), "agree": k, "agreement": k / len(rows), "agreement_ci95": wilson(k, len(rows)),
            "kappa": (k / len(rows) - chance) / (1 - chance) if chance < 1 else None,
            "ours_carried_fresh_not": sum(a and not b for a, b in zip(ours, theirs)),
            "ours_not_fresh_carried": sum(b and not a for a, b in zip(ours, theirs))}


def label_trust(rows, fresh):
    """For each of our labels: how often the fresh judge gave the same one."""
    out = {}
    for label in LABELS:
        mine = [r for r in rows if r["label"] == label]
        k = sum(fresh[r["item"]] == label for r in mine)
        out[label] = {"n": len(mine), "same": k, "share": k / len(mine) if mine else None,
                      "ci95": wilson(k, len(mine)) if mine else None}
    return out


def report(folder, fresh_sheet=None, user_sheet=None):
    """Agreement of our labels with the fresh judge and, if the user's sheet is filled, with the user."""
    folder = Path(folder)
    key = json.loads((folder / "answer_key.json").read_text(encoding="utf-8"))
    items = {r["item"]: r for r in key["items"]}
    fresh = read_sheet(fresh_sheet or folder / "fresh_sheet.csv", items)
    judged = [r for r in items.values() if r["method"] == "judge"]
    ignored = [r for r in items.values() if r["method"] == "pattern"]
    main = compare([r["label"] for r in judged], [fresh[r["item"]] for r in judged])
    by_type = {}
    for t in sorted({r["type"] for r in judged}):
        rows = [r for r in judged if r["type"] == t]
        k = sum(r["label"] == fresh[r["item"]] for r in rows)
        by_type[t] = {"n": len(rows), "agreement": k / len(rows)}
    total = sum(r["weight"] for r in judged)
    missed = [r for r in ignored if fresh[r["item"]] in ANSWERS]
    caught_w = sum(r["weight"] for r in judged if fresh[r["item"]] in ANSWERS)
    missed_w = sum(r["weight"] for r in missed)
    out = {
        "seed": key["seed"], "unjudged_left_out": key["unjudged_left_out"],
        "fresh_judge": main, "fresh_judge_by_type": by_type,
        # the sample takes rare labels more often; weights undo that
        "agreement_weighted_to_all_messages": sum(r["weight"] for r in judged if r["label"] == fresh[r["item"]]) / total,
        "pass": main["agreement"] >= PASS_AGREEMENT and main["kappa"] is not None and main["kappa"] >= PASS_KAPPA,
        "pass_rule": {"agreement": PASS_AGREEMENT, "kappa": PASS_KAPPA},
        # looked at after round 3 had failed on the four labels (DESIGN 7.3); it does not turn a fail into a pass
        "carried_or_not": carried_or_not(judged, fresh),
        "carried_or_not_by_type": {t: carried_or_not([r for r in judged if r["type"] == t], fresh) for t in by_type},
        "label_trust": label_trust(judged, fresh),
        "pattern_misses": {"n": len(ignored), "missed": len(missed), "items": [r["item"] for r in missed],
                           "share_missed_ci95": wilson(len(missed), len(ignored)),
                           "estimated_share_of_answers_caught": caught_w / (caught_w + missed_w) if caught_w + missed_w else None},
        "disagreements": [{**{k: r[k] for k in ("item", "run_id", "round", "node", "slot", "type", "method")},
                           "ours": r["label"], "fresh": fresh[r["item"]]}
                          for r in items.values() if r["label"] != fresh[r["item"]]],
        "user": None,
    }
    path = Path(user_sheet or folder / "user_sheet.csv")
    if _is_blank(path):
        return out
    user = read_sheet(path, key["user_items"])
    ids = sorted(user)
    ours, theirs = [items[i]["label"] for i in ids], [user[i] for i in ids]
    k = sum(x == y for x, y in zip(ours, theirs))
    kf = sum(fresh[i] == user[i] for i in ids)
    out["user"] = {"n": len(ids), "our_accuracy": k / len(ids), "our_accuracy_ci95": wilson(k, len(ids)),
                   "kappa": cohen_kappa(ours, theirs), "fresh_judge_accuracy": kf / len(ids),
                   "fresh_judge_accuracy_ci95": wilson(kf, len(ids)),
                   "table_rows_ours_columns_user": compare(ours, theirs)["table_rows_ours_columns_theirs"]}
    return out


def _is_blank(path):
    """True if the user has not written any label yet."""
    if not path.exists():
        return True
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return not any((r.get("your_label") or "").strip() for r in csv.DictReader(fh))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.label_check", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw", help="pick the sample and write the blank sheets")
    d.add_argument("--facts", default="data/facts.json")
    d.add_argument("--runs", default="results/runs")
    d.add_argument("--labels", default="results/labels")
    d.add_argument("--dir", default="results/label_check/round1")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--allow-fewer", action="store_true")
    d.add_argument("--exclude", action="append", default=[], metavar="DIR",
                   help="folder of an earlier round: its runs and messages are left out (repeat for more rounds)")
    r = sub.add_parser("report", help="compare the filled sheets with our labels")
    r.add_argument("--dir", default="results/label_check/round1")
    r.add_argument("--fresh", help="filled fresh sheet (default: fresh_sheet.csv in --dir)")
    r.add_argument("--user", help="filled user sheet (default: user_sheet.csv in --dir)")
    r.add_argument("--out", help="default: report.json in --dir")
    args = p.parse_args(argv)
    try:
        if args.command == "draw":
            j, i, u = draw(args.runs, args.labels, load_facts(args.facts), args.dir, args.seed,
                           allow_fewer=args.allow_fewer, exclude=args.exclude)
            print(f"{j} judged and {i} pattern-ignored messages in {args.dir}/fresh_sheet.csv, {u} in user_sheet.csv")
        else:
            result = report(args.dir, args.fresh, args.user)
            out = Path(args.out or Path(args.dir) / "report.json")
            out.write_text(json.dumps(result, indent=1), encoding="utf-8")
            m = result["fresh_judge"]
            print(f"agreement {m['agreement']:.3f}, kappa {m['kappa']}, pass {result['pass']}, "
                  f"user sheet {'read' if result['user'] else 'still blank'}; written to {out}")
    except (FactsError, ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
