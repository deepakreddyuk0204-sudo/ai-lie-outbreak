# Progress

**Next step:** G1, G2, G4, G5 and G2X are finished (300 runs) and labelled with judge `s4`, which is frozen. The defence prompts are fixed and checked (format check all "go", prompts `24878e2b`; do not change them now). Running since 2026-12-23 evening: G3 and G3C with two processes (`--share 1/2` and `2/2`, `--parallel 5`), then G6 alone (other model). Then `blocks score`, label check **round 4** (`label_check draw --dir results/label_check/round4 --seed 4` with `--exclude` for rounds 1, 2 and 3) with a NEW fresh judge: this is the test of "carried or not", marks 0.85 and 0.60 (DESIGN 7.3). Then the audit (`python -m outbreak.audit draw`, a fresh judge reads only `results/audit/sheet.md` and `codebook.md`, its answers go in `results/audit/labels.csv` with the columns item and your_label, `audit report`), analyse (adds `audited` and `tests_without_negation` by itself), detector, charts, fresh review, README. The user has round 3's 20 messages (`round3/user_sheet.csv`); run `label_check report --dir results/label_check/round3` when it is filled. Server: port 11436, started with OLLAMA_NUM_PARALLEL=10 and OLLAMA_MODELS="/Users/deepak/Documents/Ollama Models".

## Decisions from the user (2026-12-22)
- Downloads approved: qwen3:8b, ministral-3:3b, and the listed Python packages inside the project.
- Experiment time budget: about 8 hours of machine time in total. Size the full grid from the speed measured in the pilot.
- Git identity: Deepak <deepak@localhost>, this repo only.
- Subagents: the session that built this could not load `.claude/agents/`, so the user chose stand-ins (built-in general agent, same role file and effort, model by family). Used for Part 1 only; see the 2026-12-23 note at the end.

## Checklist
- [x] Setup: machine check, questions, repo, subagent files, CLAUDE.md, PROGRESS.md
- [x] Setup: models downloaded, Python environment built
- [x] Part 1 (architect): prior work read, DESIGN.md written and checked by the lead
- [x] Part 2 (builder): networks and message rounds
- [x] Part 2 (builder): fake and Ollama backends, JSONL logs, tests
- [x] Part 3 (architect): 20 lies with matched true facts
- [x] Part 3 (architect): scorer (repeats, mutates, rejects, ignores)
- [x] Part 3: oddness check (3 number targets stay flagged: number0, number1, number2) and gold check with the real judge (0.925 on 53 held-out messages, 49 right)
- [ ] Part 3: 100+ labels re-checked by a separate fresh judge, agreement reported
- [ ] Part 3 (user): 20 labels checked by hand, accuracy reported
- [x] Part 4 (builder): blocks, metrics, statistics and pilot report, tested on fake runs
- [x] Part 4 (builder): pilot run, 35 runs, all finished
- [ ] Part 4 (builder): full grid with no-lie controls, resumable
- [ ] Part 4 (builder): spread, speed and mutation with confidence intervals
- [x] Part 5 (scientist): defence arms and detector built and tested on fake runs
- [ ] Part 5 (scientist): patient-zero detector against three baselines, on held-out facts and networks
- [ ] Part 5 (scientist): three defences and their cost in true information
- [x] Part 6 (builder): live map with replay from saved logs, checked in the browser on fake runs (1440x900, 1280x720, 375 wide, light and dark)
- [x] Part 6: live map replays a REAL run (pilot run number0 chain false, checked in the browser, no console errors)
- [ ] Part 7 (fresh scientist): review, fixes, re-check
- [ ] Part 8 (writer): README, charts, limitations, demo script
- [ ] Clean-install check of the README

## Decisions from the design (2026-12-23)
- Fresh judge for the 100+ labels: a fresh Claude subagent (told to the user in setup).
- The cut level (DESIGN 14.3) is set from measured speed BEFORE any grid result is seen. The code's estimate decides; the default grid fits if s <= 1.91 seconds per qwen3:8b call with the assumed weights.
- Q1 is exploratory: 4 facts per type can only show very large differences.

## Fairness fixes approved before any real result (2026-12-23, all applied)
1. Under the `solo` fallback, repeating the checker's correction is `rejects`, not a mutation.
2. The checker's file no longer holds the companion fact, because that fact is the lost-truth measure.
3. The placebo checker matches calls, not delivered notes. Say so and report notes sent.
4. Only agents' messages open the witness's record. A checker note does not.
5. The shuffled-truth leak test shuffles the truth for training and for scoring.
6. The share-of-words feature gains a little from the set-up. A detector without it is reported beside the main one.
7. The evidence marks which sentences are about the slot.
8. "Text helps" may be claimed only if the detector beats its graph-only version.
9. Defence prompts get a format-only check on 2 or 3 cells before the pilot is frozen.

## Pilot (2026-12-23)
- Settings stand: WORDS 45, config c0. Pooled `solo` spread 0.565 (band 0.30 to 0.75). Whatever the judge fix does to the labels, it cannot pass 0.708 pooled or 0.878 on one network, because the rest never passed the patterns.
- **Label check round 1 FAILED:** agreement 0.73, kappa 0.52 (needs 0.85 and 0.60), 100 messages, fresh judge. Our judge called faithful clipped sentences "mutates" (18 of 20 were "repeats"). Kept in `results/label_check/round1/`; the labels it judged are in the commit that adds this line.
- **Round 2 FAILED** (judge `s3`): 0.71, kappa 0.54. **Round 3 FAILED** (judge `s4`, reads only the relevant sentences): 0.82, kappa 0.73. Three judges tried, so no more tuning: the four-way label is not used for claims. Spread needs only "carried or not": 0.92, kappa 0.83 in round 3, looked at after the fact, so round 4 tests it on new runs. Mutation comes from a fresh-judge audit (DESIGN 7.3).
- **Out of the planned order, on purpose:** the agent runs of G1, G2, G4, G5 and G2X started before the judge passed. No agent prompt, record gate or pattern uses the judge, and labels are made afterwards. If the patterns ever change, these runs must be made again.
- **Defence check, second try: go.** On the held-back half of the facts the checker finds 62 of 80 planted contradictions and gives 6 of 80 false alarms (marks set before: 70% and 10%). It finds only 10 of 20 when both versions are in the updates. `source_rule`: 1 of 90 trimmed. Results: `results/checker_competence/`, `results/defence_check.json`.
- **Defence check, first try: not a go.** The fact-checker answered OK 15 of 15 times, also next to a plain contradiction, and `source_rule` had 4 of 90 messages trimmed (limit 2%). Prompts go back to the scientist, tuned only on hand-made messages, before any defence run is scored.
- **Speed:** 0.93 s per call with two processes side by side, not the 0.52 s of the speed test, whose prompts were too short. The plan uses 0.93 (`results/bench_real.json`): nothing cut, G2 on all four networks added, about 6.7 hours.

## GPU sharing
- 2026-12-23 13:11: the other session said \"GPU free\". Real runs may start.
- Our own server: port 11436, started with `OLLAMA_HOST=127.0.0.1:11436 OLLAMA_MODELS=\"/Users/deepak/Documents/Ollama Models\" OLLAMA_NUM_PARALLEL=4 OLLAMA_NOPRUNE=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m ollama serve`. Set `OUTBREAK_OLLAMA_URL=http://127.0.0.1:11436`. Stop only this one at the end.
- Speed (results/bench.json): 0.53 s per qwen3:8b agent call at 4 in parallel (1.00 s at 1), judge 1.10 s with the new prompt, ministral 0.31 s. The whole default grid and both additions fit.
- 2026-12-23: another session of the user's ("Hallucination DNA") needs the GPU alone for about 4 to 7 hours. Agreed that it goes first. Run NO local model here until it says it is finished, or the user changes the order. Its Ollama server is on port 11435: never touch it. Ours is 11434.
- Work that needs no GPU meanwhile: none left. Parts 1 to 6 code and the chart script (`python -m outbreak.charts --out results`) are done and tested on fake runs.
- 2026-12-23, 10:51: that session says NOT free yet. Its run has five arms and only the first had ended; its 12:35 estimate may slip. It will send "GPU free". A process ending is not enough: wait for the message. Until then also avoid heavy CPU use (no full test runs unless code changes).

## Blocked or tried
- Named subagents do not load in the first session ("Agent type 'architect' not found"). Retried; the CLI could not confirm them because it is not logged in.
- 2026-12-23: the named subagents became available later in the same session. Part 1 was already running on a stand-in; load tests passed on the exact models (architect and scientist: claude-opus-5-6; builder and writer: claude-sonnet-5-6), so use the named ones from Part 2 on. A `tools:` line was added to each file because one bare load used about 95,000 tokens with every tool attached.
- Part 2: the Ollama backend is tested only against a local stub. First real call, digest lookup, `think: false` and parallel speed are still unverified.
