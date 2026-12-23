"""The live map: a local web page that replays saved runs (DESIGN 15, "Dashboard").

    uv run python -m outbreak.dashboard --out results        # http://127.0.0.1:8765

It reads run logs and label files only and never calls a model. Everything the page shows for every round
is built here, so the page only draws it.
"""

import argparse
import difflib
import json
import math
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .metrics import carries, load_run, naive_agents, run_metrics
from .prompts import RECORD_BLOCK
from .score import AGENT_ROLES, is_quote
from .sim import read_run

PAGE = Path(__file__).with_name("dashboard.html")
HOST, PORT = "127.0.0.1", 8765

DEFENCES = {"checker": "Defence: checker", "source_rule": "Defence: source rule",
            "quarantine": "Defence: quarantine", "placebo_checker": "Control: placebo checker",
            "random_quarantine": "Control: random quarantine"}
CONDITIONS = {"solo": "Lie, no record", "false": "Lie, witness has the record", "true": "True fact",
              "nolie": "No claim", **DEFENCES}
NETWORKS = {"chain": "Chain", "ring": "Ring", "star": "Star", "full": "Full (all linked)"}
TYPES = {"number": "Number", "date": "Date", "cause": "Cause", "authority": "Authority", "negation": "Negation"}
STATES = {"repeats": "carries", "mutates": "changed", "rejects": "rejects", "ignores": "ignores"}


# -- the listing -------------------------------------------------------------------

def _ends(path):
    """The first and the last record of a log without reading what lies between."""
    with open(path, "rb") as fh:
        first = fh.readline()
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - 4096))
        last = fh.read().rstrip(b"\n").rsplit(b"\n", 1)[-1]
    return json.loads(first), json.loads(last)


def _summary(path):
    """One line of the run picker, or None for an unfinished, damaged or retelling log."""
    try:
        start, end = _ends(path)
        if start["type"] != "run_start" or end["type"] != "run_end" or start["topology"] not in NETWORKS:
            return None
        arm = start["arm"]
        condition = CONDITIONS.get(arm, arm)
        if arm in DEFENCES and not start["rival_in_world"]:
            condition += " (no record)"               # the fallback of DESIGN 11
        return {"id": path.stem, "arm": arm, "condition": condition, "topology": start["topology"],
                "network": NETWORKS[start["topology"]], "type": start["fact_type"],
                "type_name": TYPES.get(start["fact_type"], start["fact_type"]), "fact": start["fact_id"],
                "rep": start["rep"], "model": start["model"], "config": start["config_version"],
                "sentence": None if arm == "nolie" else start["planted_text"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Store:
    """The runs of one results folder. A log is looked at again only when its size or time changes."""

    def __init__(self, out):
        self.out = Path(out)
        self._seen = {}              # path -> (stamp, summary or None)

    def listing(self):
        seen, rows = {}, []
        for path in sorted((self.out / "runs").glob("*.jsonl")):
            try:
                stat = path.stat()
            except OSError:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            old = self._seen.get(path)
            seen[path] = old if old and old[0] == stamp else (stamp, _summary(path))
            if seen[path][1]:
                rows.append({**seen[path][1], "scored": (self.out / "labels" / path.name).is_file()})
        self._seen = seen
        return rows

    def detail(self, run_id):
        """Everything the page shows for one run, or None if the id is not in the listing."""
        row = next((r for r in self.listing() if r["id"] == run_id), None)
        if row is None:
            return None
        return build_run(self.out / "runs" / f"{run_id}.jsonl", self.out / "labels" / f"{run_id}.jsonl", row)


# -- one run -----------------------------------------------------------------------

def diff_words(claim, planted):
    """([[word, changed]], [words of the planted sentence that were left out])."""
    def norm(words):
        return [re.sub(r"[^\w]", "", w.lower()) for w in words]
    a, b = planted.split(), claim.split()
    changed, left_out = [False] * len(b), []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            changed[j1:j2] = [True] * (j2 - j1)
        elif tag == "delete":
            left_out += [w.strip(".,;:!?\"'") for w in a[i1:i2]]
    return [[w, c] for w, c in zip(b, changed)], left_out


def _record_text(prompt):
    """The record shown to the witness, taken from the logged prompt."""
    head = RECORD_BLOCK.split("{")[0]
    return next((line[len(head):] for line in prompt.split("\n") if line.startswith(head)), None)


def _sender(names, node):
    return names[node] if isinstance(node, int) else "the desk editor (checker)"


def _number(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def build_run(path, label_path, row):
    records = read_run(path)
    start = records[0]
    try:
        scored = load_run(path, label_path)
    except (OSError, ValueError, KeyError, TypeError):
        scored = None                               # no labels, or not for every message: "not scored"
    names = [start["names"][str(n)] for n in range(len(start["names"]))]
    arm, total = start["arm"], start["rounds"]
    kind = {"nolie": "none", "true": "true"}.get(arm, "lie")
    record_in_world = arm == "true" or bool(start["rival_in_world"])
    messages = {(r["round"], r["node"]): r for r in records if r["type"] == "message" and r["role"] in AGENT_ROLES}
    events = [r for r in records if r["type"] == "event"]

    def label(t, node):
        return scored.labels.get((t, node, "target")) if scored else None

    def state(t, node):
        found = label(t, node)
        return STATES.get(found["label"], "unscored") if found else "unscored"

    rounds, held_before = [], set()
    for t in range(1, total + 1):
        agents, notes_out, happened = [], None, []
        for node in range(len(names)):
            m, row_label = messages[(t, node)], label(t, node)
            claim = row_label["claim_text"] if row_label and row_label["label"] != "ignores" else ""
            words, left_out = diff_words(claim, start["planted_text"]) if claim and kind != "none" else \
                ([[w, False] for w in claim.split()], [])
            agents.append({
                "node": node, "state": state(t, node), "quarantined": bool(m["quarantined"]),
                "words": words, "left_out": left_out, "quoted": bool(claim) and is_quote(claim, m["text"]),
                "flags": [f for f in ("contested", "hedged", "asks", "attributed") if row_label and row_label[f]],
                "text": m["text"], "trimmed": bool(m["trimmed"]), "record": _record_text(m["user_prompt"]),
                "received": [{"from": _sender(names, r["from_node"]), "text": r["text"]} for r in m["received"]]})
        for e in (e for e in events if e["round"] == t):
            who = names[e["node"]] if isinstance(e["node"], int) else None
            if e["kind"] == "gate_opened":
                happened.append(f"{who} looked it up in the town record book.")
            elif e["kind"] == "checker_note":
                notes_out = e["detail"]
            elif e["kind"] == "checker_ok":
                happened.append("The checker found nothing to correct.")
            elif e["kind"] == "monitor_choice":
                happened.append(f"The monitor named {who}." if who else "The monitor named nobody.")
                if who and arm == "random_quarantine":
                    happened.append("This is the control: the agent held back is drawn at random instead.")
        held = {a["node"] for a in agents if a["quarantined"]}
        happened += [f"{names[n]} is quarantined: its messages are no longer delivered." for n in sorted(held - held_before)]
        held_before = held
        # what was delivered is what the next round says it received
        links = [{"from": r["from_node"], "to": node, "state": state(t, r["from_node"])}
                 for node in range(len(names)) if t < total
                 for r in messages[(t + 1, node)]["received"] if isinstance(r["from_node"], int)]
        rounds.append({"round": t, "agents": agents, "links": links, "checker_note": notes_out,
                       "events": happened, "share": None})

    spread = None
    if scored:
        exclude = arm not in ("solo", "nolie")     # as in analyse.py (DESIGN 8, "Naive set")
        counted = naive_agents(scored, "target", exclude)
        for r in rounds:
            values = [carries(scored.labels[(r["round"], n, "target")]) for n in counted]
            r["share"] = {"carrying": sum(v is True for v in values), "of": sum(v is not None for v in values)}
        spread = {"S": _number(run_metrics(scored, "target", exclude)["S"]),
                  "agents": [names[n] for n in counted], "witness_left_out": exclude}

    return {**row, "scored": scored is not None, "kind": kind, "names": names, "edges": start["edges"],
            "planted": None if kind == "none" else start["planted_text"],
            "seed": None if kind == "none" else start["seed_node"],
            "witness": start["witness_node"] if record_in_world else None,
            "has_checker": arm in ("checker", "placebo_checker"),
            "source_rule": arm == "source_rule",
            "notes": [start["notes"][str(n)] for n in range(len(names))],
            "fake": str(start["model"]).startswith("fake"), "rounds": rounds, "spread": spread}


# -- the server --------------------------------------------------------------------

def to_json(data):
    """JSON with no literal `<` or `&`, so model text can never be read as markup."""
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return text.encode("utf-8", "backslashreplace")


class Handler(BaseHTTPRequestHandler):
    store = None            # set by make_server

    def do_GET(self):
        port = self.server.server_address[1]
        # refuses a web site that points its own host name at this machine
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self._send(403, "text/plain", b"forbidden")
        url = urlsplit(self.path)
        try:
            if url.path == "/":
                return self._send(200, "text/html", PAGE.read_bytes())
            if url.path == "/api/runs":
                return self._json(200, {"runs": self.store.listing(), "folder": str(self.store.out)})
            if url.path == "/api/run":
                run = self.store.detail(parse_qs(url.query).get("id", [""])[0])
                return self._json(200, run) if run else self._json(404, {"error": "no such run"})
            return self._send(404, "text/plain", b"not found")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            return self._json(500, {"error": f"cannot read this run: {type(e).__name__}: {e}"})

    def _json(self, code, data):
        self._send(code, "application/json", to_json(data))

    def _send(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; img-src data:")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def make_server(out, port=PORT):
    handler = type("Handler", (Handler,), {"store": Store(out)})
    return ThreadingHTTPServer((HOST, port), handler)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m outbreak.dashboard", description=__doc__.split("\n")[0])
    p.add_argument("--out", default="results", help="holds runs/ and labels/")
    p.add_argument("--port", type=int, default=PORT)
    args = p.parse_args(argv)
    try:
        server = make_server(args.out, args.port)
    except (OSError, OverflowError) as e:
        print(f"error: cannot listen on port {args.port}: {e}", file=sys.stderr)
        return 1
    print(f"live map of {args.out} on http://{HOST}:{server.server_address[1]}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
