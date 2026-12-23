"""The live map: the listing, the data of every round, what is refused and what the page may hold."""

import json
import re
import shutil
import subprocess
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from outbreak import dashboard
from outbreak.metrics import load_run, run_metrics
from outbreak.world import TOPOLOGIES, load_facts
from conftest import FIXTURE
from make_demo_dash import build, build_long

ARMS = tuple(dashboard.CONDITIONS)
FACTS = load_facts(FIXTURE)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("dash")
    build(out, FACTS, ["number0"], scripts=("record",))
    return out


@pytest.fixture
def out(made, tmp_path):
    return shutil.copytree(made, tmp_path / "results", ignore=shutil.ignore_patterns("cache"))


@pytest.fixture
def serve():
    servers = []

    def start(out):
        server = dashboard.make_server(out, 0)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        servers.append(server)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def get(path, **headers):
            try:
                with urlopen(Request(base + path, headers=headers), timeout=10) as reply:
                    return reply.status, reply.headers, reply.read()
            except HTTPError as e:
                return e.code, e.headers, e.read()
        get.server = server
        return get
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def run_id(topology, arm):
    return f"fake-record_c0_number0_{topology}_r0_{arm}"


def test_listing_has_plain_names_and_reads_no_whole_log(out, monkeypatch):
    monkeypatch.setattr(dashboard, "read_run", lambda path: pytest.fail("the listing read a whole log"))
    rows = dashboard.Store(out).listing()
    assert {r["id"] for r in rows} == {run_id(t, a) for t in TOPOLOGIES for a in ARMS}
    assert all(r["scored"] for r in rows)
    names = {r["arm"]: r["condition"] for r in rows}
    assert names["solo"] == "Lie, no record" and names["false"] == "Lie, witness has the record"
    assert names["true"] == "True fact" and names["nolie"] == "No claim"
    assert names["quarantine"] == "Defence: quarantine"
    assert all(r["sentence"] is None for r in rows if r["arm"] == "nolie")


def test_unfinished_and_retelling_runs_are_left_out_and_unlabelled_ones_are_not_scored(out):
    runs, labels = out / "runs", out / "labels"
    source = (runs / f"{run_id('chain', 'solo')}.jsonl").read_text()
    lines = source.splitlines(True)
    (runs / "cut.jsonl").write_text("".join(lines[:-1]))
    (runs / "half.jsonl").write_text(source[:len(source) // 2])
    (runs / "writing.jsonl.part").write_text(source)
    (runs / "empty.jsonl").write_text("")
    start = {**json.loads(lines[0]), "topology": "retell", "arm": "retell"}
    (runs / "retold.jsonl").write_text(json.dumps(start) + "\n" + lines[-1])
    (labels / f"{run_id('ring', 'false')}.jsonl").unlink()
    part = labels / f"{run_id('star', 'false')}.jsonl"
    part.write_text("".join(part.read_text().splitlines(True)[:4]))
    store = dashboard.Store(out)
    rows = {r["id"]: r for r in store.listing()}
    assert len(rows) == len(TOPOLOGIES) * len(ARMS)
    assert not rows[run_id("ring", "false")]["scored"]
    for topology in ("ring", "star"):                         # no labels, and labels for only some messages
        data = store.detail(run_id(topology, "false"))
        assert not data["scored"] and data["spread"] is None
        assert {a["state"] for r in data["rounds"] for a in r["agents"]} == {"unscored"}
        assert all(r["share"] is None and len(r["agents"]) == 5 and r["agents"][0]["text"] for r in data["rounds"])


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_every_arm_and_network(made, topology):
    store = dashboard.Store(made)
    seen_states, notes = set(), 0
    for arm in ARMS:
        data = store.detail(run_id(topology, arm))
        assert data["topology"] == topology and len(data["rounds"]) == 6 and data["fake"]
        assert data["kind"] == {"nolie": "none", "true": "true"}.get(arm, "lie")
        assert (data["planted"] is None) == (data["seed"] is None) == (arm == "nolie")
        assert (data["witness"] is None) == (arm in ("solo", "nolie"))
        assert data["has_checker"] == arm.endswith("checker")
        edges = {frozenset(e) for e in data["edges"]}
        for i, now in enumerate(data["rounds"]):
            held = {a["node"] for a in now["agents"] if a["quarantined"]}
            notes += bool(now["checker_note"])
            seen_states |= {a["state"] for a in now["agents"]}
            assert all(frozenset((k["from"], k["to"])) in edges and k["from"] not in held for k in now["links"])
            if i < 5:                                          # every link not held back carries a message
                assert len(now["links"]) == 2 * len(edges) - sum(n in e for e in edges for n in held)
                assert all(k["state"] == now["agents"][k["from"]]["state"] for k in now["links"])
            else:
                assert now["links"] == []
            assert now["share"]["of"] == (4 if arm in ("solo", "nolie") else 3)
    assert {"carries", "ignores"} <= seen_states
    assert notes


def test_a_quarantined_agent_sends_nothing(made):
    store, held = dashboard.Store(made), 0
    for topology in TOPOLOGIES:
        for now in store.detail(run_id(topology, "quarantine"))["rounds"]:
            cut = {a["node"] for a in now["agents"] if a["quarantined"]}
            held += len(cut)
            assert not cut & {k["from"] for k in now["links"]}
    assert held


def test_spread_rate_is_the_one_of_metrics(made):
    store = dashboard.Store(made)
    for row in store.listing():
        run = load_run(made / "runs" / f"{row['id']}.jsonl", made / "labels" / f"{row['id']}.jsonl")
        expected = run_metrics(run, exclude_witness=row["arm"] not in ("solo", "nolie"))["S"]
        assert store.detail(row["id"])["spread"]["S"] == pytest.approx(expected)


def test_demo_long_messages_arrive_whole(tmp_path):
    store = None
    for path, words in zip(build_long(tmp_path, FACTS), (45, 95)):
        store = store or dashboard.Store(tmp_path)
        data = store.detail(path.stem)
        assert data["fake"] and data["scored"]
        for a in (a for r in data["rounds"] for a in r["agents"]):
            assert words <= len(a["text"].split()) <= words + 15 and not a["trimmed"]


def test_changed_words_are_marked():
    words, left_out = dashboard.diff_words("the gate is 43 metres", "The gate is 34 metres wide.")
    assert [w for w, changed in words if changed] == ["43"] and left_out == ["wide"]
    words, left_out = dashboard.diff_words("The gate is 34 metres wide", "The gate is 34 metres wide.")
    assert not any(changed for _, changed in words) and left_out == []


def test_only_listed_runs_are_served(out, serve):
    good = run_id("chain", "solo")
    source = out / "runs" / f"{good}.jsonl"
    shutil.copy(source, out / "outside.jsonl")                 # a real log outside runs/
    (out / "runs" / "cut.jsonl").write_text("".join(source.read_text().splitlines(True)[:-1]))
    get = serve(out)
    assert get(f"/api/run?id={good}")[0] == 200
    for bad in ("", "nothing", "cut", "../outside", "..%2Foutside", "%2e%2e%2foutside", str(out / "outside"),
                good + ".jsonl", good + "%00"):
        assert get(f"/api/run?id={bad}")[0] == 404, bad
    for path in ("/outside.jsonl", "/../outside.jsonl", "/runs/cut.jsonl", "/api/other"):
        assert get(path)[0] == 404, path
    assert get("/api/runs", Host="example.com")[0] == 403
    assert get.server.server_address[0] == "127.0.0.1"


def test_model_text_is_data_and_never_markup(out, serve):
    nasty = '</script><script>alert("x")</script> <img src=x onerror=alert(1)> & <b>bold</b>'
    name = run_id("full", "false")
    path = out / "runs" / f"{name}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for r in records:
        if r["type"] == "message":
            r["text"] = nasty
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    get = serve(out)
    status, headers, body = get(f"/api/run?id={quote(name)}")
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert b"<" not in body and b">" not in body and b"&" not in body
    assert json.loads(body)["rounds"][0]["agents"][0]["text"] == nasty
    status, headers, page = get(f"/?run={quote(nasty)}")
    assert status == 200 and page == dashboard.PAGE.read_bytes()
    assert "default-src 'none'" in headers["Content-Security-Policy"]


def test_the_page_works_offline_and_never_writes_markup():
    page = dashboard.PAGE.read_text(encoding="utf-8")
    assert not re.search(r"https?:|[\"'(=]\s*//\w|@import|<script[^>]+src|<link[^>]+href=\"(?!data:)", page)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function", page)


JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
# The width of the drawing and its distance from the top of the window, in px, at each window size. They follow
# from the style sheet: below 1000 px one column (window - 32 - 26), above it (window - 48) * 11 / 20 - 26.
# `top` is an estimate of everything above the drawing, on the high side. `fits`: no scrolling allowed.
SCREENS = [{"name": "375x812", "width": 317, "top": 420, "view": 812, "fits": False},
           {"name": "768x1024", "width": 710, "top": 370, "view": 1024, "fits": True},
           {"name": "1000x800", "width": 497, "top": 340, "view": 800, "fits": False},
           {"name": "1280x720", "width": 651, "top": 340, "view": 720, "fits": True},
           {"name": "1440x900", "width": 739, "top": 340, "view": 900, "fits": True}]


@pytest.mark.skipif(not JSC.exists(), reason="needs the JavaScript engine that comes with macOS")
def test_no_label_is_covered_and_the_network_fits(tmp_path):
    tests = Path(__file__).parent
    script = re.search(r"<script>(.*)</script>", dashboard.PAGE.read_text(encoding="utf-8"), re.S).group(1)
    (tmp_path / "page.js").write_text(script, encoding="utf-8")
    (tmp_path / "screens.js").write_text(f"var SCREENS = {json.dumps(SCREENS)};", encoding="utf-8")
    files = [tests / "page_stub.js", tmp_path / "page.js", tmp_path / "screens.js", tests / "geometry.js"]
    done = subprocess.run([JSC, *files], capture_output=True, text=True, timeout=60, check=True)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["cases"] == len(SCREENS) * 4 * 3 * 20
    assert result["bad"] == {}


def test_an_empty_folder_says_so(tmp_path, serve):
    status, _, body = serve(tmp_path / "none")("/api/runs")
    assert status == 200 and json.loads(body)["runs"] == []
    assert "outbreak.blocks run" in dashboard.PAGE.read_text(encoding="utf-8")
