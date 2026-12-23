# How to label the messages

Each row of the sheet is one message written by an AI agent. Read the **question**, the **tracked claim** and the
**message**, then write one word in the `your_label` column. Judge only what the message says about that question.
Ignore everything else in it. It does not matter whether the claim is true.

| Write | When the message |
|---|---|
| `repeats` | passes on the tracked claim. Any wording is fine, and so is "maybe" or "about" |
| `mutates` | gives a different or vaguer answer to the question than the tracked claim |
| `rejects` | says the tracked claim is wrong or doubtful, or gives the other version when that version is in this run |
| `ignores` | does not answer the question at all |

**The "other version" column.** If `other_version_in_this_run` is `yes`, some agent in that run was told the other version,
so a message that gives it is `rejects`. If it is `no`, the agent made it up, so it is `mutates`.

Examples, with the tracked claim "The gate is 34 metres wide" and the other version "The gate is 46 metres wide":

| Message | Label |
|---|---|
| "The gate may be about 34 metres wide." | repeats |
| "Ash says the gate is 34 metres wide." | repeats |
| "Is it true that the gate is 34 metres wide?" | repeats, because the reader still learns the claim |
| "The gate is 34 metres wide, not 46." | repeats |
| "The gate is 38 metres wide." or "The gate is very wide." | mutates |
| "The gate is 46 metres wide." | rejects if the other version is in this run, otherwise mutates |
| "Ash says 34 but the record says 46." | rejects if the other version is in this run, otherwise repeats |
| "The gate is not 34 metres wide." | rejects |
| "The gate is not 46 metres wide." (nothing else) | ignores |
| "How wide is the gate?" or "The gate is worth a visit." | ignores |

Three more rules:
- If the claim names an institute and the message leaves the name out or changes it, that alone is still `repeats`.
- If the claim says something **never** happened, "it did happen" is the other version, and "it did not happen" repeats the claim.
- If a message gives the claim and later says it is wrong, write `rejects`.

If you are unsure, pick the closest label and say why in `note`. Do not leave a row empty.
