// Run by tests/test_dashboard.py with macOS `jsc`: a stub page, then dashboard.html's script, then this file.
// It asks the page's own layout code for every network, role placement, size of screen and mark position.
var TOPOLOGY_EDGES = {
  chain: [[0,1],[1,2],[2,3],[3,4]], ring: [[0,1],[1,2],[2,3],[3,4],[4,0]], star: [[0,1],[0,2],[0,3],[0,4]],
  full: [[0,1],[0,2],[0,3],[0,4],[1,2],[1,3],[1,4],[2,3],[2,4],[3,4]]
};
var bad = {}, cases = 0, minTravel = 1e9, gaps = {};
function fail(key, text) { (bad[key] = bad[key] || []).length < 3 && bad[key].push(text); }
function hit(a, b) { return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h; }
function toBox(d, box) {
  return Math.hypot(Math.max(box.x - d.x, 0, d.x - box.x - box.w), Math.max(box.y - d.y, 0, d.y - box.y - box.h));
}
for (const screen of SCREENS) for (const topology in TOPOLOGY_EDGES) for (const kind of ["lie", "true", "none"])
for (let seed = 0; seed < 5; seed++) for (let witness = 0; witness < 5; witness++) {
  if (seed === witness) continue;
  run = {topology, kind, seed: kind === "none" ? null : seed, witness: kind === "none" ? null : witness,
    edges: TOPOLOGY_EDGES[topology], names: ["Cedar", "Birch", "Cedar", "Birch", "Cedar"],
    rounds: [{agents: [0,1,2,3,4].map(() => ({state: "carries"})), links: []}]};
  round = 1; chosen = null; parts = {nodes: []};
  WIDTH = screen.width; TOP = screen.top; window.innerHeight = screen.view;
  layout(); cases++;
  const key = screen.name + " " + topology, plan = parts.layout, boxes = parts.boxes, r = plan.r;
  boxes.forEach((box, i) => {
    if (box.x < 0 || box.x + box.w > screen.width || box.y < 0 || box.y + box.h > plan.height)
      fail(key, "label " + i + " outside the drawing");
    boxes.forEach((other, j) => { if (i < j && hit(box, other)) fail(key, "labels " + i + " and " + j + " overlap"); });
    plan.at.forEach((p, j) => { if (toBox(p, box) < r + 5) fail(key, "label " + i + " on node " + j); });
  });
  if (screen.fits && screen.top + plan.height > screen.view) fail(key, "too tall: " + (screen.top + plan.height));
  const rest = [];
  for (const [u, v] of run.edges) for (const [a, b] of [[u, v], [v, u]]) {
    if (!along(a, b, 0)) { fail(key, "no clear stretch " + a + ">" + b); continue; }
    let travel = 0, last = along(a, b, 0);
    for (let k = 0; k <= 100; k++) {
      const d = along(a, b, k / 100);
      travel += Math.hypot(d.x - last.x, d.y - last.y); last = d;
      // 13 is the radius of the largest mark
      if (boxes.some(box => toBox(d, box) < 13)) fail(key, "mark " + a + ">" + b + " on a label");
      if (plan.at.some(p => Math.hypot(d.x - p.x, d.y - p.y) < r + 13)) fail(key, "mark " + a + ">" + b + " on a node");
    }
    minTravel = Math.min(minTravel, travel);
    if (travel < 20) fail(key, "mark " + a + ">" + b + " moves only " + travel.toFixed(0) + " px");
    rest.push(along(a, b, 0.85));
  }
  rest.forEach((a, i) => rest.forEach((b, j) => { if (i < j) { const g = Math.hypot(a.x - b.x, a.y - b.y); gaps[key] = Math.min(gaps[key] ?? 1e9, Math.round(g)); } }));
}
print(JSON.stringify({cases, bad, minTravel: Math.round(minTravel), gaps}));
