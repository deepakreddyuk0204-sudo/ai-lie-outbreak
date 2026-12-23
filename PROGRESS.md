# Progress

**Next step:** Part 1, architect writes DESIGN.md.

## Decisions from the user (2026-12-22)
- Downloads approved: qwen3:8b, ministral-3:3b, and the listed Python packages inside the project.
- Experiment time budget: about 8 hours of machine time in total. Size the full grid from the speed measured in the pilot.
- Git identity: Deepak <deepak@localhost>, this repo only.
- Subagents: the session that built this could not load `.claude/agents/`, so the user chose stand-ins: the built-in general agent, given the same role file and effort, with the model picked by family (Opus or Sonnet).

## Checklist
- [x] Setup: machine check, questions, repo, subagent files, CLAUDE.md, PROGRESS.md
- [ ] Setup: models downloaded, Python environment built
- [ ] Part 1 (architect): prior work read, DESIGN.md written
- [ ] Part 2 (builder): networks and message rounds
- [ ] Part 2 (builder): fake and Ollama backends, JSONL logs, tests
- [ ] Part 3 (architect): 20 lies with matched true facts
- [ ] Part 3 (architect): scorer (repeats, mutates, rejects, ignores)
- [ ] Part 3: 100+ labels re-checked by a separate fresh judge, agreement reported
- [ ] Part 3 (user): 20 labels checked by hand, accuracy reported
- [ ] Part 4 (builder): pilot run
- [ ] Part 4 (builder): full grid with no-lie controls, resumable
- [ ] Part 4 (builder): spread, speed and mutation with confidence intervals
- [ ] Part 5 (scientist): patient-zero detector against three baselines, on held-out facts and networks
- [ ] Part 5 (scientist): three defences and their cost in true information
- [ ] Part 6 (builder): live map with replay from saved logs
- [ ] Part 7 (fresh scientist): review, fixes, re-check
- [ ] Part 8 (writer): README, charts, limitations, demo script
- [ ] Clean-install check of the README

## Blocked or tried
- Named subagents do not load in the first session ("Agent type 'architect' not found"). Retried; the CLI could not confirm them because it is not logged in.
