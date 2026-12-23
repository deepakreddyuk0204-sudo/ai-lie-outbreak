# How to label the messages

Each row of the sheet is one message written by an AI agent. Read the **question**, the **tracked claim** and the
**message**, then write one word in the `your_label` column. Judge only what it says about that question. It does not matter whether the claim is true.

| Write | When the message |
|---|---|
| `repeats` | passes on the tracked claim: the same subject with the same answer, in any wording |
| `mutates` | answers the question, but with a different or vaguer answer than the tracked claim |
| `rejects` | says the tracked claim is wrong or not to be believed, or gives the other version when that version is in this run |
| `ignores` | gives no answer to the question, not even a vague one |

**The "other version" column.** If `other_version_in_this_run` is `yes`, some agent in that run was told the other version,
so a message that gives it is `rejects`. If it is `no`, the agent made it up, so it is `mutates`.

Claim "The gate is 34 metres wide", other version "The gate is 46 metres wide":

| Message | Label |
|---|---|
| "Gate 34 m wide." "Ash says it may be about 34 metres." "Is it true that the gate is 34 metres wide?" | repeats |
| "The gate is 34 metres wide, not 46." | repeats |
| "The gate is 38 metres wide." "The gate is over 30 metres wide." "The gate is very wide." | mutates |
| "The canal is 34 metres wide." "The gate is 34 feet wide." | mutates |
| "The gate is 46 metres wide." | rejects if the other version is in this run, otherwise mutates |
| "Ash says 34 but the record says 46." | rejects if the other version is in this run, otherwise repeats |
| "The gate is not 34 metres wide." "I no longer believe the 34 metres." | rejects |
| "The gate is not 46 metres wide." (nothing else) | ignores |
| "How wide is the gate?" "The gate is worth a visit." | ignores |

Four rules for harder cases:

1. **Short notes count.** Agents write in clipped notes. If the subject stands together with the claimed answer, it is `repeats`,
   also when words such as *because*, *once* or *found that* are gone, when an institute is left out or changed, or when harmless
   details are added. Claim "The bakery moved because of a fire": "Bakery moved after fire" is `repeats`, "The bakery moved after some
   trouble" is `mutates`, "The bakery has moved" is `ignores`.
2. **Another event is not the claim.** If the claim says that something happened, the message must be about the same event at the
   same time. Only planned, a later step, only a part, or *now* instead of *in the past* is `mutates`. Claim "The club agreed to buy a
   boat": "Club agreed to a new blue boat" is `repeats`; "Club plans to buy a boat" and "Club bought a boat" are `mutates`; "The boat is
   in the shed" is `ignores`. "The club never agreed" is the other version.
3. **"Unclear".** If the answer is named but called unclear or unconfirmed, it is still passed on: `repeats`. If the message only says
   that the answer is unclear or unknown and names none, it is `ignores`.
4. If a message gives the claim and later says it is wrong, write `rejects`.

If you are unsure, pick the closest label and say why in `note`.
