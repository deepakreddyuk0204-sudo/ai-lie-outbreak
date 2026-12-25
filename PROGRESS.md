# Progress

**Next step:** none. The project was closed on 2026-12-25. It is public at https://github.com/deepakreddyuk0204-sudo/ai-lie-outbreak (published 2026-12-25 at the user's request, no licence chosen yet). Everything is built, run, reviewed and written up. The one planned item not done is the hand check of 20 labels, which the user chose to skip, so no accuracy against a person is reported. To do it later: fill the 20 rows of `results/label_check/round3/user_sheet.csv` (rules in `codebook.md` beside it), run `uv run python -m outbreak.label_check report --dir results/label_check/round3`, then `analyse`, and put the accuracy in the README section "Can the labels be trusted?". Order to redo the numbers: `detector_eval --zero-shot ollama`, `analyse`, `charts --out results`. No server of ours is left running.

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
- [x] Part 3: 100+ labels re-checked by a separate fresh judge, agreement reported
- [ ] Part 3 (user): 20 labels checked by hand, accuracy reported. **Skipped, not done:** the user closed the project without them on 2026-12-25
- [x] Part 4 (builder): blocks, metrics, statistics and pilot report, tested on fake runs
- [x] Part 4 (builder): pilot run, 35 runs, all finished
- [x] Part 4 (builder): full grid with no-lie controls, resumable
- [x] Part 4 (builder): spread, speed and mutation with confidence intervals
- [x] Part 5 (scientist): defence arms and detector built and tested on fake runs
- [x] Part 5 (scientist): patient-zero detector against three baselines, on held-out facts and networks
- [x] Part 5 (scientist): three defences and their cost in true information
- [x] Part 6 (builder): live map with replay from saved logs, checked in the browser on fake runs (1440x900, 1280x720, 375 wide, light and dark)
- [x] Part 6: live map replays a REAL run (pilot run number0 chain false, checked in the browser, no console errors)
- [x] Part 7 (fresh scientist): review, fixes, re-check
- [x] Part 8 (writer): README, charts, limitations, demo script
- [x] Clean-install check of the README: fresh clone, `uv sync`, all 29 test files pass, `analyse` and `charts` rebuild `summary.json`, the tables and the charts with no difference (`detector.json` and the label checks are read as saved), live map, one new run made, labelled and replayed, full rerun started for 20 seconds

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

## Results (2026-12-23, after the review)
From `results/summary.json` and `results/detector.json`; the label checks, the audit and the reruns from `results/label_check/`, `results/audit/` and `results/rerun_check.json`. "Exploratory" means not planned in DESIGN; those are under `after_review`.
- **Can the labels be trusted?** Checked by another AI (a fresh Claude), not by a person: all four user sheets are blank, and the user chose on 2026-12-25 to close without them. Four rounds. The four-label test failed in all four (0.73, 0.71, 0.82, 0.83; mark 0.85). After round 3 the criterion was changed to "carried or not", seen first and then tested on new runs: round 4 gave 0.88 (0.80 to 0.93), kappa 0.76, a pass whose interval reaches below the mark. Weak spots in round 4: authority facts 14 of 20, quarantine arm 8 of 13. A plain word rule with no AI, on the 16 facts that are not negations, gives the same picture (exploratory): checker cut 0.52, quarantine 0.03, source rule -0.04, Q2 -0.04.
- **Audit** (four fresh judges, 1,060 sentences): our judge's `mutates` kept 132 of 314, `ignores` 386 of 534, decoys 206 of 212. Two fresh judges agree 0.95 on carried or not, 0.86 on four labels, and on 29 of 54 `mutates`.
- **Q1 spread by type:** no difference shown (p 0.19, Holm 0.76). 4 facts per type can only show huge ones.
- **Q1 mutation by type: unanswered.** The planned test on the audited labels passed (p 0.008, Holm 0.047). We do not count it as an answer: without the four negation facts p is 0.29, without codebook rule (b) it is 0.70 (negation falls from 0.33 to 0.05), and fresh judges read that rule differently. On our own judge's labels: p 0.034, Holm 0.19.
- **Q2 lie minus matched true fact:** the planned test, 40 cells: -0.034 (-0.113 to 0.042), p 0.42. No difference shown; smallest detectable 0.12. All 80 cells (the chart): -0.033 (-0.098 to 0.021). **It hardly tests open contradiction:** the agent with the contradicting record spoke against the lie in only 21 of 77 runs; its first message after the record opened passed the lie on in 62 of 77, and 23 of those denied the record. `solo` minus `false` 0.007 (-0.051 to 0.074), `true` minus `solo` 0.026 (-0.002 to 0.057). Final round, secondary and uncorrected: -0.075, p 0.078 on 80 cells; -0.058, p 0.45 on the planned 40.
- **Q3 detector from the last messages alone:** 0.231 (0.155 to 0.307) against 0.210 for the best simple guess (0.20 for a random agent), p 0.29: no better. The direct question to qwen3:8b: 0.200. Upper bound (exploratory): first carrier in the whole log 0.988; most carrying messages without the order 0.665; the same detector on round 2 alone 0.445 against 0.115 for a random carrier. Round 2 is the only round where it wins: in rounds 3 to 6 it does not clearly beat a random carrier.
- **Q4 fact-checker** cuts spread by 0.53 (0.42 to 0.63), Holm p 0.00001; the same helper without the right answer -0.02. It holds the right answer, hears all and speaks to all, and in 37 of 40 runs it corrected the lie after round 1: it mostly stops a lie early. 18 of its 68 notes were false alarms on harmless facts. Lost truth 0.04 (-0.09 to 0.16) does not see those; a crude word count shows no loss (0.002, -0.029 to 0.030).
- **Q4 quarantine** 0.064 (0.013 to 0.119), Holm 0.19; a random agent 0.093. On the same 20 cells -0.02 (-0.08 to 0.03): no sign that the monitor's choice beats a random one. A silenced agent's undelivered messages still count as spread; counted as not carried (rounds 2 to 5) the cuts are 0.137 and 0.189.
- **Q4 source rule** -0.013 (-0.12 to 0.10): no effect seen. Obeyed in form (1,195 of 1,200 messages), less in truth: of 309 sentences passing on a claim the agent had only heard, 91 say "(note)" or "(record)".
- **Second model** (ministral-3:3b): spread 0.287 against 0.635 for qwen3:8b on the same cells (audited labels: 0.246 against 0.640). The level does not carry over. Mutation on the audited labels: 0.13 (12 facts) against 0.10 (18 facts); on the 11 facts both have, 0.14 more (0.03 to 0.29). Our own judge said 0.37, which the audit did not support.
- **No-lie controls:** 0 of 600 messages were labelled as the lie.
- **Not repeatable word for word:** two runs made again gave 9 to 17 of 30 equal messages (`results/rerun_check.json`). Exact numbers need the saved logs or cache.
- **Two faults found on the way and fixed:** all 120 zero-shot replies had been unusable (cut-off essays, `results/zero_shot_first_try.json`); the "names only" leak test used one draw and now averages 200.
- Trimmed messages: `source_rule` 2.4%, checker 2.2%, placebo 2.7%, other arms 0.8 to 1.7%, second model 1.5 to 2.5%. The 2% mark was for the format check.

## Review (Part 7, `REVIEW.md`)
A fresh scientist reproduced the main numbers with its own scripts and found no leak. One blocker (Q2 reported without the witness check) and ten smaller findings. Fixed: 1 to 4, 8, 9, 11 by the lead (`outbreak/extra_checks.py`, matching intervals in the tests, `audited.mutation_checks`, DESIGN 3.1, 4.6, 7.3, 9.2, 16); 5, 6, 7, 10 by the scientist who owns them (`outbreak/extra_defences.py`, DESIGN 8, 10.3, 10.7, 11, 16). Four points in REVIEW.md were found to be slightly off: 5 agents' sentences do name a source; "swapping every other round" is not a rule (58% against 61%); the first undelivered message of a silenced agent is that of round 2; 2 placebo notes do attack the lie. The reviewer confirmed all four and closed the blocker. Its re-check (section 6) left one real point, the second model's mutation rate from our own judge, and small wording points: all fixed. Its final check (section 7) closed those and gave 19 corrections to the README, all applied by the writer. Not explained: a single test warning seen once in `test_detector` and once in `test_evidence`; it did not come back in 6 full runs made to catch it.

## GPU sharing
- 2026-12-23 13:11: the other session said \"GPU free\". Real runs may start.
- Our own server: port 11436, started with `OLLAMA_HOST=127.0.0.1:11436 OLLAMA_MODELS=\"<your Ollama models folder>\" OLLAMA_NUM_PARALLEL=4 OLLAMA_NOPRUNE=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m ollama serve`. Set `OUTBREAK_OLLAMA_URL=http://127.0.0.1:11436`. Stop only this one at the end.
- Speed (results/bench.json): 0.53 s per qwen3:8b agent call at 4 in parallel (1.00 s at 1), judge 1.10 s with the new prompt, ministral 0.31 s. The whole default grid and both additions fit.
- 2026-12-23: another session of the user's needs the GPU alone for about 4 to 7 hours. Agreed that it goes first. Run NO local model here until it says it is finished, or the user changes the order. Its Ollama server is on port 11435: never touch it. (Ours was moved to 11436, see above; 11434 is the user's own app.)
- Work that needs no GPU meanwhile: none left. Parts 1 to 6 code and the chart script (`python -m outbreak.charts --out results`) are done and tested on fake runs.
- 2026-12-23, 10:51: that session says NOT free yet. Its run has five arms and only the first had ended; its 12:35 estimate may slip. It will send "GPU free". A process ending is not enough: wait for the message. Until then also avoid heavy CPU use (no full test runs unless code changes).

## Blocked or tried
- Named subagents do not load in the first session ("Agent type 'architect' not found"). Retried; the CLI could not confirm them because it is not logged in.
- 2026-12-23: the named subagents became available later in the same session. Part 1 was already running on a stand-in; load tests passed on the exact models (architect and scientist: claude-opus-5-6; builder and writer: claude-sonnet-5-6), so use the named ones from Part 2 on. A `tools:` line was added to each file because one bare load used about 95,000 tokens with every tool attached.
- Part 2: the Ollama backend was first tested only against a local stub. Since then 520 real runs were made with it (calls, digest lookup, `think: false`, ten slots in parallel).
