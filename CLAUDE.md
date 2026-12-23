# AI Lie Outbreak

## Goal
Plant a false fact in one AI agent inside a network of agents, then measure how it spreads and mutates, find "patient zero", and test ways to stop it.

## Research questions
1. Which kinds of lie spread fastest and mutate most?
2. Does a lie spread differently from a matched true fact?
3. Can a model find the source from PARTIAL logs better than simple guesses?
4. Which defence cuts spread most, and what does it cost in lost true information?

## Working rules
- Work continuously. Do not stop to ask "shall I continue?".
- After every task: run tests, commit, update PROGRESS.md with what is done and the exact next step.
- On any restart or resume, read CLAUDE.md, PROGRESS.md and git log first, then continue from the next step. Do not redo finished work.
- If blocked, try two other approaches, log it in PROGRESS.md, and move to other work that does not depend on it.
- Stop and ask only for: spending money, deleting files you did not create, anything outside the project folder, or publishing or pushing anywhere.
- Never invent results. A null or negative result is reported as it is.
- Save usage: give each subagent only the files it needs, and test on small runs first.
- Facts are about FICTIONAL places, companies and people only.
- No paid API. Local Ollama models only: qwen3:8b and ministral-3:3b.
- The patient-zero detector sees only final-round messages and the network shape. Never the injection record or full timestamps.
- Every number in the write-up must come from a results file.

## Definition of Done
Tests pass, the dashboard replays a real run, all four questions are answered with evidence (or marked unanswered with the reason), the review has no open problems, and the README works from a clean install.

## Owners
| Role | Model | Effort | Owns |
|---|---|---|---|
| architect | claude-opus-5-6 | high | DESIGN.md, fact set, scorer |
| builder | claude-sonnet-5-6 | medium | simulator, experiment runner, dashboard |
| scientist | claude-opus-5-6 | xhigh | detector, defences, final review (fresh instance) |
| writer | claude-sonnet-5-6 | low | README and write-up |

Role instructions are in `.claude/agents/`. PROGRESS.md says how they are being run.

## Environment
Mac M4 Pro, 24 GB RAM. Python 3.13 in `.venv`, managed with uv (`uv sync`). Run all tests with `./run_tests.sh`: it runs the test files in parallel, so put slow tests in separate files.
