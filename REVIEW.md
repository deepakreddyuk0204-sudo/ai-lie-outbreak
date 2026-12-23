# Review (Part 7, fresh reviewer, 2026-12-23)

I built none of this. I wrote my own scripts for the numbers. They read the raw logs and labels and do not import `metrics`, `analyse` or `stats`.
Checks marked **exploratory** were not planned in DESIGN. They must not be reported as tests.
Sections 1 to 5 are the first review. Statements in them that turned out to be wrong are corrected in place and marked **[corrected]**. Section 6 is the re-check of the fixes.

**Short answer:** the numbers are right and I found no leak. One claim (Q2) does not mean what the design says it means. That is the one blocker. Several other claims need changed wording.

## 1. Reproduced numbers

| Number | Ours (`summary.json`) | Mine | Same to 3 decimals |
|---|---|---|---|
| S in `solo`, all | 0.585 | 0.585 | yes |
| S number / date / cause | 0.717 / 0.596 / 0.615 | 0.717 / 0.596 / 0.615 | yes |
| S authority / negation | 0.644 / 0.354 | 0.644 / 0.354 | yes |
| Q2, 40 cells (the test) | -0.034, p 0.424 | -0.034, p 0.424 | yes |
| Q2, 80 cells (the chart) | -0.033 (-0.098 to 0.021) | -0.033 (-0.098 to 0.022) | yes |
| Q2, final round, 80 cells | -0.075 (-0.150 to -0.004) | the same | yes |
| Checker: lie cut / truth lost | 0.526 / 0.039 | 0.526 / 0.039 | yes |
| Source rule | -0.013 / 0.041 | -0.013 / 0.041 | yes |
| Quarantine | 0.064 / 0.004 | 0.064 / 0.004 | yes |
| Placebo checker | -0.017 / -0.019 | -0.017 / -0.019 | yes |
| Random quarantine | 0.093 / 0.009 | 0.093 / 0.009 | yes |
| Detector / random carrier | 0.231 / 0.210 | 0.231 / 0.210 | yes |
| Q3 p (largest of five) | 0.295 | 0.295 | yes |
| Q4 raw p: checker / source rule / quarantine | 0.0000019 / 0.823 / 0.031 | the same | yes |
| Q1 raw p: spread / mutation | 0.189 / 0.034 | 0.188 / 0.036 | random draws differ |
| Holm: checker / quarantine / Q1 mutation | 0.000013 / 0.188 / 0.188 | the same | yes |
| Holm: Q1 spread | 0.755 | 0.751 | random draws differ |
| Holm: Q2 / Q3 / source rule | 0.884 each | 0.884 each | yes |

My intervals use other random draws, so their ends can differ by up to 0.005.

**Re-runs**
- `./run_tests.sh`: all 27 files pass.
- `outbreak.analyse` on a scratch copy: `summary.json` and all seven tables are identical, byte for byte.
- `outbreak.detector_eval` without `--zero-shot`: everything the same except the missing zero-shot numbers.
- Two runs simulated again, twice each, with empty caches: see finding 9.

## 2. Findings, most serious first

### 1. BLOCKER. Q2: the lie was mostly not contradicted, and nobody says so
Owner: lead (wording), architect (DESIGN 3.1 and 16).

DESIGN 3.1 says Q2 shows "what happens to a statement when a knowledgeable agent contradicts it". In most runs that agent did not contradict it. It read the record and sided with its neighbour.

`false` arm, 80 runs. The record opened in 77.
- First message of the witness after it saw the record: 62 of 77 still pass on the lie. Only 7 reject it. 8 say nothing on it.
- 23 of the 62 deny their own record (I read all 23). Example (date0, chain): the record says 1957, the witness writes "first ran in 1966, not 1957".
- The witness rejects the lie at any time in only 21 of 77 runs.
- It carries the claim in 68% of its later messages. In the `true` arm it is 76%.

So the two arms were nearly the same treatment. `solo` minus `false` is 0.007 (`summary.json`), which fits: the record cut almost nothing.

Exploratory: in the 21 runs where the witness did reject, false minus true is -0.138. In the other 56 it is 0.004. **[corrected]** Those are means over runs. Over facts, the unit of DESIGN 9.1, they are -0.083 (-0.201 to 0.029) and -0.003. These groups were not made by chance, so this is a hint only.

**Fix:** report this check beside Q2. Say the result is about *holding* a contradicting record, not about *hearing* a contradiction. Add it to DESIGN 16. The finding is interesting in itself: qwen3:8b often trusts a colleague over its own record.

### 2. SHOULD FIX. Q2 mixes two sets of runs in one line
Owner: lead. `PROGRESS.md:64` gives -0.034 (-0.098 to 0.021), p 0.42.
- -0.034 and p 0.42 come from the 40 planned cells.
- The interval comes from all 80 cells, where the value is -0.033 and my p is 0.32.
- The interval that belongs to the 40 cells is about -0.114 to 0.041. It is not in `summary.json`.

**Fix:** add the 40-cell interval to the analysis. Never put the two sets in one line.

### 3. SHOULD FIX. Q1 mutation: the planned test passed, and the results do not say so
Owner: lead. DESIGN 7.3 says M is read from the audited labels. On those labels the test gives raw p 0.0078, Holm p 0.047 (`summary.json`, `audited.tests`). `PROGRESS.md:63` leaves this out.

The rule set in advance was "unanswered if types cannot be told apart". By that rule it is not automatically unanswered. There are still good reasons not to claim it (exploratory, my numbers, audited labels):
- Without codebook rule (b): p 0.70. Negation falls from 0.33 to 0.05.
- Without the negation facts: p 0.29.
- Two fresh judges agree on only 29 of 54 `mutates`.

Also, "0.30 falls to 0.01" uses our own judge's `mutates`, which DESIGN 7.3 says not to use for M.

**Fix:** state the passed test first, then why it is not claimed. Use the audited numbers.

### 4. SHOULD FIX. The final-round difference is not a finding
Owner: lead. The interval (-0.150 to -0.004) leaves out 0, but:
- The sign-flip test gives p 0.078 on the same 80 cells.
- On the 40 planned cells it is -0.058 (-0.183 to 0.058), p 0.45.
- By round (2 to 6) the difference is 0.000, -0.031, 0.006, -0.042, -0.075.
- It is one of many secondary numbers, with no correction.

**Fix:** report it as a secondary number, with the p value and the other rounds beside it.

### 5. SHOULD FIX. Fact-checker: say what kind of help this was
Owner: lead (wording), scientist (cost measure).
- Every one of the 40 runs got a correction of the lie. In 37 it came after round 1, so neighbours read the lie and the correction together. This is mostly *stopping a lie early*, not cleaning up a spread one.
- The placebo is fair on calls, reach and form. It is not equal on notes: it sent notes in 9 of 20 runs, and none gave the true version. **[corrected]** I first wrote "none about the lie". Two of its 14 notes do attack a sentence with the lie, by mistake (negation1 star, number3 full). So it shows that the helper alone does nothing. It cannot split "true content" from "a note that attacks this claim".
- 18 of the 68 notes "corrected" a harmless filler fact, in 14 of 40 runs. The cost measure cannot see this, because the companion fact is not in the checker's file.
- Exploratory word count on fillers: no loss seen (-0.014, -0.050 to 0.017). This is a crude measure.
- The witness held the same truth and cut almost nothing (finding 1). So what worked was a trusted voice that told everyone, not the truth being present.

S is computed on the same agents and chances in both arms. I checked this.

**Fix:** add these points to the claim and to the limits.

### 6. SHOULD FIX. Quarantine: messages nobody receives still count as spread
Owner: scientist. A silenced agent keeps writing. `metrics.py` (`run_metrics`) counts its messages although they reach nobody. So silencing does not lower S by itself, but S is then not quite "spread". Exploratory:

| How the silenced agent counts | Quarantine cut | Random cut |
|---|---|---|
| As now | 0.064 | 0.093 |
| Left out of S | 0.060 | 0.082 |
| Its undelivered messages count as not carried **[corrected]** | 0.157 | 0.211 |

**[corrected]** I first gave 0.143 and 0.189. I started at the round 3 message. The logs show that nobody receives the round 2 message either.

The conclusion does not change. The size of the cut does.
The random control is matched well: one agent cut in every cell of both arms. It has only 20 cells. On those same 20 cells quarantine cuts 0.072.

**Fix:** say how these messages are counted, and give the third row as a check.

### 7. SHOULD FIX. Q3: say what the null covers
Owner: scientist. The set-up is fair and the null is not empty. Exploratory, from existing logs:

| What the investigator sees | Method | Accuracy |
|---|---|---|
| Whole log with order | first agent to carry the claim | 0.988 |
| All rounds, order removed | agent with most carrying messages | 0.665 |
| Round 2 only | same detector / random carrier | 0.445 / 0.115 |
| Round 3 only | same | 0.397 / 0.375 |
| Round 4 only | same | 0.152 / 0.214 |
| Round 5 only | same | 0.370 / 0.317 |
| Round 6 only (the real test) | same | 0.231 / 0.210 |

- The detector can find a signal when there is one (round 2, p 0.0001 against random carrier).
- From round 3 on it never clearly beats a random carrier. So the null does not hang on round 6.
- The *level* does hang on the round. The seed carries its own claim in 20% of runs in round 2 and 80% in round 3. **[corrected]** I first wrote that agents swap messages every other round. That is not a rule. Over all rounds the seed carries next in 58% of cases after carrying and in 61% after not carrying. Only 12 of 80 seeds switch at every step.
- Two of the nine features are always 0 (`attributes`, `named_as_source`): almost no agent names a source. **[corrected]** I first wrote "no agent ever". Of 908 last-round sentences about the statement, 5 name an agent. None of them reaches the features. The detector had little text to work with.

**Fix:** add the upper bound, the level by round and the two empty features to the write-up.

### 8. SHOULD FIX. Label quality: the short version leaves out the history
Owner: lead. DESIGN 7.3 is open about it. `PROGRESS.md:61` is not. A reader needs all of this in one place:
- Four rounds. The first three failed the original test on four labels. The fourth failed it too (0.83).
- After round 3 the criterion was changed to "carried or not". This was seen first and then tested on new runs. That is fair, but it is a changed criterion.
- The interval (0.80 to 0.93) reaches below the 0.85 mark.
- The checker is another AI (Claude), not a person. All four user sheets are still blank.
- Weak spots in round 4: authority facts 14 of 20, quarantine arm 8 of 13.

In its favour (exploratory): a plain word rule with no AI, on the 16 facts that are not negations, gives a checker cut of 0.516, quarantine 0.030, source rule -0.039 and Q2 -0.036. The picture is the same.

### 9. MINOR. The same seeds do not give the same text
Owner: writer (README), builder. With empty caches:

| Run | Saved against rerun 1 | Saved against rerun 2 | Rerun 1 against rerun 2 |
|---|---|---|---|
| number0, chain, `false` | 17 of 30 messages equal | 17 of 30 | 30 of 30 |
| date3, full, `solo` | 9 of 30 | 14 of 30 | 9 of 30 |

Each time one reply differs for an identical prompt, and the rest follows from that. The number of messages with the claim changed by 0 to 2 per run. DESIGN 4.6 warns of this. **Fix:** the README must say that the exact numbers come back only from the saved logs or cache.

### 10. MINOR. Source rule: obeyed in form, often not in truth
Owner: lead. 1,195 of 1,200 messages carry a valid tag (0 of 2,400 without the rule). So the null is not because agents ignored the rule. But of 309 claim sentences by agents who only heard the claim, 188 name the seed and 91 say "(note)" or "(record)", which is false. **[corrected]** I first gave 186 and 87. I had missed tags that stand behind the full stop. **Fix:** add both counts.

### 11. MINOR. Results that are missing from the summary in PROGRESS.md
Owner: lead.
- The second model: S in `solo` is 0.287, against 0.635 for the main model on the same cells. So the level of spread does not carry over.
- `solo` minus `false` (0.007) and `true` minus `solo` (0.026), the split that DESIGN 3.1 promises.
- "Against 0.20 for guessing": the strongest simple guess is 0.210.
- The last line of `PROGRESS.md` still calls the Ollama backend unverified.

## 3. Checked and fine

- **Lie arm against true arm:** in all 77 cells where the record opened, the first differing prompt differs in one line, the record. All 808 earlier messages are identical, also to `solo`. Notes, roles, seeds and settings match in all 80 cells.
- **No-lie runs:** 0 of 600 messages labelled as anything but `ignores`.
- **Impossible carriers:** no agent carries the claim before it could have heard it.
- **Split:** in all 20 folds no test fact and no test network is in training. Each run is tested once.
- **Evidence files:** 240 files, only the allowed fields. `carries` and the source match the logs. Three baselines recomputed from evidence and key: no mismatch.
- **Names-only score of 0.34:** chance. Over 150 other renamings the mean is 0.201.
- **Files:** 520 runs, one judge version, one prompt version per arm, no empty message, no retry.
- **Resampling** is by fact, as designed. No run is counted twice.
- **Labels by eye:** one full run and 24 random labels. I would question 1 or 2, both `mutates` against `repeats`.

## 4. Verdict on each claim

| Claim | Verdict |
|---|---|
| a. Fact-checker | **Supported with changed wording:** "A helper that holds the right answer and writes to everyone cut spread by 0.53 (0.42 to 0.63), mostly by correcting the lie as it was first heard. The same helper without that line did nothing (-0.02). About a quarter of its notes were false alarms on other facts, and our cost measure does not cover those." |
| b. Quarantine | **Supported with changed wording:** "We saw no sign that the monitor's choice beats a random one (difference -0.02, -0.08 to 0.03, 20 cells)." Say how silenced messages are counted. |
| c. Show your source | **Supported with changed wording:** "Agents followed the rule in form (1,195 of 1,200 messages), and we saw no effect on spread (-0.01, -0.12 to 0.10)." "No effect" is too strong: the interval allows about 0.1 either way. |
| d. Lies against true facts | **Supported with changed wording:** "No difference shown. But the agent with the contradicting record spoke against the lie in only 21 of 77 runs, so this hardly tests open contradiction." The final-round number is secondary, p 0.078. |
| e. Q1 spread | **Supported.** |
| e. Q1 mutation "unanswered" | **Supported with changed wording:** "The planned test on audited labels passed (Holm p 0.047), but it rests on the negation facts and one codebook rule, so we do not count it as an answer." |
| f. Detector | **Supported with changed wording:** "From the last messages alone, no better than simple guesses (0.231 against 0.210). With the whole log the source is almost always clear (0.99, exploratory)." |
| g. Label quality | **Supported with changed wording:** as in finding 8. The description in DESIGN is honest. The short one is incomplete. |

## 5. Not checked

- The live map, and the README (not written yet).
- Delay, mutation distance, retelling and the captions were open here. They are now checked, see section 6.
- The oddness check, the checker competence test and the source-rule trial.
- The audit answers themselves. I used them but did not relabel them.
- A rerun of a defence arm. I reran only one `false` and one `solo` run.
- The zero-shot detector was not asked again.
- Accuracy against a human: not possible until the user fills a sheet.

## 6. Re-check (2026-12-23, after commits 3ea64d5 and 39d8edc)

**Short answer:** the blocker is closed. One "should fix" is open: a number in the second-model line that was added as a fix for finding 11. The rest is minor wording. No older number changed.

| Finding | State | Why |
|---|---|---|
| 1. Witness check (blocker) | **Closed** | 77, 62, 23, 7, 8, 21, 68% and 76% all match mine. It stands in DESIGN 3.1 and 16, in PROGRESS and under both Q2 charts. The -0.083 is right: it is a mean over facts, mine was over runs. |
| 2. Two sets of runs in one line | **Closed** | The 40-cell interval (-0.113 to 0.042) is in the file and matches mine. The chart still does not say that it uses all 80 cells (open item C). |
| 3. Q1 mutation | **Closed** | p 0.0078, Holm 0.047, then 0.70 and 0.29, all as I get them. DESIGN says openly that "unanswered" was decided after seeing the data. |
| 4. Final round | **Closed** | p 0.078 and 0.45, and all five rounds, match mine. |
| 5. Fact-checker | **Closed** | 37 of 40, 68 notes, 18 on fillers, 14 placebo notes in 9 runs: all match. Their word rule gives 0.002, mine -0.014. Both show no loss. |
| 6. Silenced agent | **Closed, one wrong reason** | 0.157 and 0.211 are right, mine were not. Open item B. |
| 7. What the Q3 null covers | **Closed in the file, wording open** | Every accuracy matches mine. PROGRESS gives only one round (open item D). |
| 8. Label history | **Closed** | All four rounds, both marks, the counts by type, and round 4 by arm match the sheets. I did not recount rounds 1 to 3 by arm. |
| 9. Same seeds, other text | **Closed so far** | `rerun_check.json` matches my rerun files. The README must still say it. |
| 10. Source tags | **Closed** | 91 is right. With tags behind the full stop counted, I get 91 too. |
| 11. Missing results | **Open** | Spread, the split, 0.210 and the last line are fixed. The mutation rate that was added is misleading (open item A). |

**The four statements said to be slightly off:** all four corrections are right. I checked each in the raw logs and changed sections 2 and 5 above.

### Still open

**A. SHOULD FIX (lead). `PROGRESS.md`, "Second model": "mutation 0.37 against 0.10 (own judge's labels)".** DESIGN 7.3 says M is not read from our own judge. For the second model that judge is mostly wrong: the audit kept 58 of its 161 `mutates` messages (`solo`, `false` and `true` together). My numbers on the audited labels, `solo`, same cells:
- 0.13 (12 facts) against 0.10 (18 facts).
- On the 11 facts that both models have: +0.15 (0.03 to 0.29). With our own labels it is +0.33.
- Spread with audited labels: 0.246 against 0.640. That claim holds.

**Fix:** use the audited rate, and add it to `summary.json`, where it is missing.

**B. MINOR (scientist). DESIGN 8 and `silenced_counts` in `extra_defences.py`** say the same messages "were delivered" in the baseline. That is not true for round 6: nobody in any arm receives a round 6 message. So a silenced agent is marked down for a message that no one else delivers either. With rounds 2 to 5 only, the cuts are 0.137 and 0.189. The conclusion is the same.

**C. MINOR (lead). Labels.**
- The Q2 difference chart should say "all 80 cells; the planned test uses 40".
- The Q3 caption should say "from the last messages only".
- PROGRESS and DESIGN 7.3 say "rule 2". The rules in DESIGN 7.2 are now called (a), (b), (c).
- DESIGN 3.1, second point, still says `solo` minus `false` shows "how much contradiction cuts".

**D. MINOR (lead). PROGRESS, Q3 line.** It gives the detector on round 2 (0.445 against 0.115), the one round where it wins. Add that in rounds 3 to 6 it does not beat a random carrier.

**E. MINOR (lead). Two numbers in PROGRESS "Results".**
- "Others 0.8 to 1.7%" trimmed: this holds for qwen3:8b only. The second model has 1.5 to 2.5%.
- "All 120 zero-shot replies had been unusable" has no results file. It is true: I found 120 replies cut at 20 tokens in the call cache. But git ignores the cache.

Every other number in PROGRESS "Results" matches a results file.

### Did the fixes break anything?

- All 2,213 older entries in `summary.json` are unchanged. The tests differ only by the new `ci95`. `detector.json` is unchanged.
- All 29 test files pass. One full run printed a warning in `test_detector`. It did not come back in 7 more runs of that file, so I do not know its cause.
- `analyse` on a fresh copy gives the same `summary.json`, byte for byte. The detector gives the same per-fact scores and leak tests.

### Newly checked

- **Delay:** my own Kaplan-Meier code gives the same 15 values (overall, by type, by arm, both sets of labels).
- **Retelling and chain:** all 44 values match (share carrying, M, mutation distance).
- **Mutation distance:** 6,140 rows recomputed. 3 differ, all one sentence with "1,844", by 0.005.
- **Captions:** all 75 values with their intervals match the results files.
- **Chart images:** I looked at both Q2 charts and the Q3 chart. They are readable and match.

### Still not checked

The live map, the other four chart images, the oddness check, the checker competence test, the source-rule trial, the audit answers themselves, and a rerun of a defence arm.
