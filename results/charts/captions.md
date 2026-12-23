# Chart captions

## q2_spread_by_round.png

Share of agents carrying the lie and the matched true fact in each round.

Alt text: Share of agents carrying the claim, by round. Lie, round 1: 0% (0 to 0); Lie, round 2: 38.3% (30.8 to 45.8); Lie, round 3: 45.4% (35 to 55.4); Lie, round 4: 58.3% (47.9 to 68.8); Lie, round 5: 57.5% (47.9 to 67.1); Lie, round 6: 59.2% (50 to 67.9); Matched true fact, round 1: 0% (0 to 0); Matched true fact, round 2: 38.3% (30.8 to 45.8); Matched true fact, round 3: 47.5% (37.9 to 57.1); Matched true fact, round 4: 57.5% (47.9 to 67.5); Matched true fact, round 5: 61.7% (50.8 to 72.1); Matched true fact, round 6: 66.7% (57.1 to 75.4). Source: tables/by_round.csv; all 80 runs per arm, the planned test uses 40; the agent with the record spoke against the lie in only 21 of 77 runs.

## q1_by_type.png

Spread rate, mutation rate and rounds of delay for each type of lie.

Alt text: Spread, mutation and delay, by type of lie. Number, S: 71.7% (61.4 to 82.2); Date, S: 59.6% (42.3 to 76.9); Cause, S: 61.5% (37.3 to 82.5); Authority, S: 64.4% (51.1 to 77.8); Negation, S: 35.4% (14.5 to 56.3); Number, M: 0.4% (0 to 1.2); Date, M: 0% (0 to 0); Cause, M: 1.1% (0 to 3.3); Authority, M: 6.2% (0 to 18.8); Negation, M: 32.9% (10 to 55.7); Number, delay: 0.12 rounds (0.03 to 0.25); Date, delay: 0.7 rounds (0.03 to 1.37); Cause, delay: 0.96 rounds (0.19 to 2.05); Authority, delay: 0.56 rounds (0.12 to 0.99); Negation, delay: 2.09 rounds (1.31 to 3.06). Source: summary.json; mutation: labels of fresh judges.

## q2_difference.png

Spread rate of the lie minus that of the matched true fact, overall and by type.

Alt text: Difference in spread rate: lie minus matched true fact. All lies: -3.3 points (-9.8 to 2.1); Number: -4.3 points (-17.4 to 7.6); Date: 4.5 points (1.3 to 10.1); Cause: 5.2 points (-0.4 to 10.1); Authority: -13 points (-32.7 to 2); Negation: -9 points (-18.5 to 0.5). Source: summary.json; all 80 runs per arm, the planned test uses 40; the agent with the record spoke against the lie in only 21 of 77 runs.

## q3_patient_zero.png

How often each method names the agent where the lie was planted, from the last messages only.

Alt text: Accuracy at naming the source of the lie, from the last messages only. Detector, nobody has the record: 23.1% (15.5 to 30.8); Detector, network shape only, nobody has the record: 21.2% (14.4 to 28.9); Model asked directly, nobody has the record: 20% (12.5 to 27.5); Random agent, nobody has the record: 20% (20 to 20); Most connected agent, nobody has the record: 20% (15 to 25.8); Most confident agent, nobody has the record: 20.8% (16.7 to 25); Random agent with the claim, nobody has the record: 21% (17.1 to 25.2); Most connected with the claim, nobody has the record: 20% (15.3 to 25); Most central with the claim, nobody has the record: 20.3% (14.7 to 26); Detector, one agent has the record: 18.3% (9 to 28.7); Detector, network shape only, one agent has the record: 18.5% (12.8 to 24.6); Model asked directly, one agent has the record: 15% (5 to 25); Random agent, one agent has the record: 20% (20 to 20); Most connected agent, one agent has the record: 20% (13.2 to 28); Most confident agent, one agent has the record: 21.2% (16.5 to 26.2); Random agent with the claim, one agent has the record: 20.4% (16 to 25.4); Most connected with the claim, one agent has the record: 22.9% (16.4 to 30); Most central with the claim, one agent has the record: 25.8% (18.7 to 33.2). Source: summary.json.

## q4_defences.png

Drop in spread rate of the lie and of a true fact under each defence and control.

Alt text: Effect of each defence on the lie and on a true fact. Checker, lie cut: 52.6 points (41.9 to 62.7); Source rule, lie cut: -1.3 points (-12 to 9.7); Quarantine, lie cut: 6.4 points (1.3 to 11.9); Placebo checker, lie cut: -1.7 points (-6.8 to 2.6); Random quarantine, lie cut: 9.3 points (1.3 to 18.4); Checker, true fact lost: 3.9 points (-8.8 to 16.1); Source rule, true fact lost: 4.1 points (-7.2 to 15.5); Quarantine, true fact lost: 0.4 points (-7.7 to 8); Placebo checker, true fact lost: -1.9 points (-6.3 to 0.7); Random quarantine, true fact lost: 0.9 points (-8.2 to 9.7). Source: summary.json.

## networks.png

Spread rate of the lie on each network shape.

Alt text: Spread rate by network shape. Chain: 56.5% (43.7 to 69); Ring: 66.4% (53.1 to 78.6); Star: 59.2% (45.8 to 71.6); Full: 52% (35.8 to 68.3). Source: summary.json.

## mutation_by_step.png

Mutation rate of the lie against steps from the source, for retelling and a chain network.

Alt text: Mutation rate by number of steps from the source. Retelling, step 1: 0% (0 to 0); Retelling, step 2: 0% (0 to 0); Retelling, step 3: 0% (0 to 0); Retelling, step 4: 0% (0 to 0); Retelling, step 5: 0% (0 to 0); Retelling, step 6: 0% (0 to 0); Chain network, step 1: 1.9% (0 to 5); Chain network, step 2: 7.8% (0 to 21.9); Chain network, step 3: 12.1% (0 to 30.3); Chain network, step 4: 0% (0 to 0). Source: summary.json; mutation: labels of fresh judges.
