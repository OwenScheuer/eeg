# OpenBMI fair tests: plan and rules

**Approved by the research lead 2026-12-29 ("Start the plan"), written before any OpenBMI decoding.** It replaces steps A and B of `OPENBMI_PLAN.md`, which stopped at the audit. That failed audit stays on record. Also approved: no-feedback trials only, alignment restarting each session, scoring from trial 16.

## The rule
No OpenBMI recording is ever scored by a model trained on the same left/right order. The code checks this for every model and stops if it is broken. It also stops if two different orders agree in under 30% or over 70% of trials.

## Tests
| Test | Training | Scored on | Passes only if |
|---|---|---|---|
| **1, primary:** does extra data help? | PhysioNet + all 43 OpenBMI people, against PhysioNet alone | PhysioNet, same 10 folds | the gain's 1.5 times wider range is above 0, and removing eye signals costs less than 3 points |
| **2:** does it carry over? | PhysioNet alone | 43 OpenBMI people | it beats 1,000 made-up orders (p at most 0.05), and removing eye signals costs less than 3 points |
| **3, lead only:** OpenBMI alone | Other people with other orders | OpenBMI | No pass or fail claim |

- PhysioNet alone must first reproduce our earlier aligned predictions exactly, or nothing else runs.
- **Made-up orders:** 50 left and 50 right, shuffled. Recordings that share an order get the same made-up one.
- **Before the cue:** if the combined model in test 1 (wider range above 50%) or test 2 (made-up orders, p at most 0.05) beats chance there, that test's result is not trusted.
- **Other signals:** all tests repeated with eye and with back-of-head signals removed. Eyes alone and forearm muscles alone are tested on OpenBMI under test 3's rule.
- **Reporting:** OpenBMI scores are shown for the common order (69 recordings) and the others (17) separately, each with its own p. Never averaged with PhysioNet.
- In test 3 the p for all recordings together is approximate, because the two halves train each other.

## Unchanged
Aligned LDA, 8 movement electrodes, 8-30 Hz, 0.5-2.5 s after the cue, alignment from past trials only, every person counts equally in training, no tuning. First-of-pair trials only on PhysioNet. Development people only.

## Before the real run
Unit tests, planted bugs, a noise rehearsal, and a rehearsal with a slow drift and no brain signal, which must not pass tests 1 or 2. Then lock, run once, and recount separately. Five low-priority workers: the research lead allowed more cores on 2026-12-29.
