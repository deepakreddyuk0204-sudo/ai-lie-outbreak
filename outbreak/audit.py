"""Second reading of the labels our judge gets wrong most: `mutates` and `ignores` (DESIGN 7.3).

`draw` writes every different sentence with one of these labels, mixed blind with some `repeats` and `rejects`.
A fresh judge fills in one label per item. `read` checks the answers and saves them. `apply` swaps them into a run.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .label_check import CODEBOOK, compare, label_trust, read_sheet
from .metrics import CARRIES
from .score import LABELS, SLOTS, UNJUDGED, planted_letters, relevant_text, versions, words
from .sim import is_complete, read_run
from .world import FactsError, load_facts

AUDITED = ("mutates", "ignores")
DECOY_SHARE = 0.25          # sentences of the other labels, so the judge cannot guess what the list is for


def case_of(start, fact, slot, message):
    """What decides a label: the fact, the slot, the planted version, whether the other one is in the run, the words."""
    planted, _, in_world = planted_letters(start, slot)
    return start["fact_id"], slot, planted, bool(in_world), " ".join(words(relevant_text(fact, slot, message)))


def cases(runs_dir, labels_dir, facts):
    """{case: {"label", "text", "messages"}} for every judged message. Equal cases must have equal labels."""
    out, judges = {}, set()
    for path in sorted(Path(labels_dir).glob("*.jsonl")):
        if not is_complete(Path(runs_dir) / path.name):
            raise ValueError(f"no finished run log for the label file {path}")
        records = read_run(Path(runs_dir) / path.name)
        start, fact = records[0], facts[records[0]["fact_id"]]
        text = {(r["round"], r["node"]): r["text"] for r in records if r["type"] == "message"}
        for row in read_run(path):
            judges.add(row["judge_version"])
            if row["method"] != "judge" or row["label"] == UNJUDGED:
                continue
            message = text[(row["round"], row["node"])]
            case = case_of(start, fact, row["slot"], message)
            found = out.setdefault(case, {"labels": Counter(), "text": relevant_text(fact, row["slot"], message)})
            found["labels"][row["label"]] += 1
    if len(judges) > 1:
        raise ValueError(f"{labels_dir} mixes labels of different judges ({', '.join(sorted(judges))})")
    return out


def draw(runs_dir, labels_dir, facts, out_dir, seed=1):
    """Writes sheet.md and codebook.md for the judge, and key.json for us."""
    out = Path(out_dir)
    if (out / "key.json").exists():
        raise ValueError(f"{out} already holds an audit; use a new folder")
    found = cases(runs_dir, labels_dir, facts)
    # upper and lower case or punctuation may differ inside a case, so a few hold more than one label
    pick = sorted(c for c, x in found.items() if set(x["labels"]) & set(AUDITED))
    rest = sorted(set(found) - set(pick))
    rng = random.Random(seed)
    decoys = rng.sample(rest, min(len(rest), round(DECOY_SHARE * len(pick))))
    groups = defaultdict(list)
    for c in pick + decoys:
        groups[c[:4]].append(c)
    order = sorted(groups)
    rng.shuffle(order)
    items, sheet = [], []
    for g in order:
        fact_id, slot, planted, in_world = g
        rng.shuffle(groups[g])
        fact, claim = facts[fact_id], versions(facts[fact_id], slot)
        other = planted_letters_of(planted)
        sheet += [f"## {fact[slot]['slot_question']}", f"tracked_claim: {claim[planted]}", f"other_version: {claim[other]}",
                  f"other_version_in_this_run: {'yes' if in_world else 'no'}", ""]
        for c in groups[g]:
            item = f"a{len(items) + 1:04d}"
            items.append({"item": item, "case": list(c), "decoy": c in set(decoys),
                          "labels": dict(found[c]["labels"])})
            sheet.append(f"{item}: {found[c]['text']}")
        sheet.append("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.md").write_text("\n".join(sheet), encoding="utf-8")
    (out / "codebook.md").write_text(CODEBOOK, encoding="utf-8")
    (out / "key.json").write_text(json.dumps({"seed": seed, "different_sentences": len(found), "items": items}, indent=1),
                                  encoding="utf-8")
    return len(pick), len(decoys)


def planted_letters_of(planted):
    """The other version of the same slot: A and B are the target's, C and D the companion's."""
    return {"A": "B", "B": "A", "C": "D", "D": "C"}[planted]


def load(folder):
    """{case: label} from a filled audit, for the sentences our judge called `mutates` or `ignores`. None if there is none."""
    folder = Path(folder)
    if not (folder / "labels.csv").exists():
        return None
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    got = read_sheet(folder / "labels.csv", [x["item"] for x in key["items"]])
    return {tuple(x["case"]): got[x["item"]] for x in key["items"] if not x["decoy"]}


def apply(run, facts, table):
    """The run with audited labels in place of our `mutates` and `ignores`. Pattern-ignored messages stay as they are."""
    fact = facts[run.start["fact_id"]]
    text = {(m["round"], m["node"]): m["text"] for m in run.messages}

    def second(key, row):
        if row["method"] != "judge" or row["label"] not in AUDITED:
            return row
        case = case_of(run.start, fact, row["slot"], text[key[:2]])
        if case not in table:
            raise ValueError(f"{run.start['run_id']}: a {row['label']} sentence was not audited; draw the audit again")
        return {**row, "label": table[case]}
    return replace(run, labels={k: second(k, r) for k, r in run.labels.items()})


def report(folder):
    """How often the fresh judge kept each of our labels, per different sentence. Saved as report.json."""
    folder = Path(folder)
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    got = read_sheet(folder / "labels.csv", [x["item"] for x in key["items"]])
    rows = [{"item": x["item"], "label": max(LABELS, key=lambda k: x["labels"].get(k, 0)), "slot": x["case"][1],
             "messages": sum(x["labels"].values())} for x in key["items"]]
    table = {a: {b: 0 for b in LABELS} for a in LABELS}
    in_messages = {a: {b: 0 for b in LABELS} for a in LABELS}
    for r in rows:
        table[r["label"]][got[r["item"]]] += 1
        in_messages[r["label"]][got[r["item"]]] += r["messages"]
    out = {"items": len(rows), "decoys": sum(x["decoy"] for x in key["items"]),
           "label_trust": label_trust(rows, got),
           "label_trust_by_slot": {s: label_trust([r for r in rows if r["slot"] == s], got) for s in SLOTS},
           "table_sentences_rows_ours_columns_audit": table, "table_messages_rows_ours_columns_audit": in_messages}
    (folder / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def between_judges(folder, rounds, runs_dir, facts):
    """How far two fresh judges agree: the judge of a label check round and the judge of the audit, on the same messages.

    The first read the whole message, the second only the relevant sentences. Saved as between_judges.json.
    """
    folder, pairs = Path(folder), []
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    got = read_sheet(folder / "labels.csv", [x["item"] for x in key["items"]])
    table = {tuple(x["case"]): got[x["item"]] for x in key["items"]}
    for place in map(Path, rounds):
        items = json.loads((place / "answer_key.json").read_text(encoding="utf-8"))["items"]
        first = read_sheet(place / "fresh_sheet.csv", [x["item"] for x in items])
        for x in items:
            records = read_run(Path(runs_dir) / f"{x['run_id']}.jsonl")
            text = next(r["text"] for r in records
                        if r["type"] == "message" and (r["round"], r["node"]) == (x["round"], x["node"]))
            fact = facts[records[0]["fact_id"]]
            case = case_of(records[0], fact, x["slot"], text)
            if x["method"] == "judge" and case in table:
                pairs.append((fact["type"], first[x["item"]], table[case]))

    def both(rows):
        a, b = [x[1] for x in rows], [x[2] for x in rows]
        yes_no = compare([x in CARRIES for x in a], [x in CARRIES for x in b], (True, False))
        return {"four_labels": compare(a, b), "carried_or_not": {k: v for k, v in yes_no.items() if "table" not in k}}
    out = {"rounds": [str(p) for p in rounds], **both(pairs),
           "mutates_said_by_either": sum("mutates" in x[1:] for x in pairs),
           "mutates_said_by_both": sum(x[1] == x[2] == "mutates" for x in pairs),
           "by_type": {k: both([x for x in pairs if x[0] == k]) for k in sorted({x[0] for x in pairs})}}
    (folder / "between_judges.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.audit", description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("draw", "report", "judges"))
    p.add_argument("--facts", default="data/facts.json")
    p.add_argument("--runs", default="results/runs")
    p.add_argument("--labels", default="results/labels")
    p.add_argument("--dir", default="results/audit")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--round", nargs="+", default=[], help="judges: folders of the label check rounds")
    args = p.parse_args(argv)
    try:
        if args.command == "draw":
            n, decoys = draw(args.runs, args.labels, load_facts(args.facts), args.dir, args.seed)
            print(f"{n} sentences and {decoys} others mixed in, in {args.dir}/sheet.md")
        elif args.command == "judges":
            r = between_judges(args.dir, args.round, args.runs, load_facts(args.facts))
            for name in ("four_labels", "carried_or_not"):
                print(f"{name}: {r[name]['agree']} of {r[name]['n']}, kappa {r[name]['kappa']:.2f}")
            print(f"mutates: said by either {r['mutates_said_by_either']}, by both {r['mutates_said_by_both']}")
        else:
            for label, x in report(args.dir)["label_trust"].items():
                print(f"{label}: {x['same']} of {x['n']} kept")
    except (FactsError, ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
