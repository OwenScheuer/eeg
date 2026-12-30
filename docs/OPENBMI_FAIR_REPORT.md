# OpenBMI fair tests: report

2026-12-29. Run once with locked rules (`OPENBMI_FAIR_PLAN.md`). 83 PhysioNet and 43 OpenBMI development people. No holdout person was downloaded or opened. **Awaiting review.**

## In short
- **Extra data did not help.** Adding 43 OpenBMI people left PhysioNet at 64.8%. Test 1 did not pass.
- **The decoder carries over to another lab.** Trained only on PhysioNet, it scores 66.7% on OpenBMI people it has never seen. Test 2 passed.
- **Some OpenBMI people probably moved.** Forearm muscles alone give the hand away 64.7% of the time, so "imagined" is not fully certain there.

## Test 1: does extra data help on PhysioNet? No
| Training | Score | Eyes removed | Before the cue |
|---|---|---|---|
| PhysioNet only | 64.8% [61.7, 67.8] | 66.0% | 50.4% |
| PhysioNet + OpenBMI | 64.8% [61.5, 68.0] | 65.1% | 50.0% |

Change: **-0.0 points [-2.1, +2.1]**, widened [-3.2, +3.2]. A gain or loss smaller than about 3 points can't be ruled out. PhysioNet-only reproduced our earlier answers exactly.

## Tests 2 and 3: scores on OpenBMI
| Condition | Test 2: trained on PhysioNet | Test 3: trained on OpenBMI, other orders |
|---|---|---|
| **Movement sensors** | **66.7%** [63.4, 70.0] | 68.2% [64.6, 71.8] |
| Left / right | 65.0 / 68.5% | 68.5 / 67.9% |
| Common order (69 recordings) | 66.5% | 68.0% |
| Other orders (17 recordings) | 65.3% | 66.1% |
| Eye signals removed | 67.1% | 68.7% |
| Back-of-head signals removed | 67.2% | 68.6% |
| Before the cue | 50.0% (p = 0.51) | 49.8% (p = 0.59) |
| Eyes alone | not run | 61.7% |
| Forearm muscles alone | not run | 64.7% |

Movement-sensor scores beat all 1,000 made-up orders (p = 0.001), also in the common and other orders separately. In test 2, 41 of 43 people score above 50%. Test 3 is a lead only, by the rules. The two columns are not a fair race: test 3 was trained on fewer or repeated recordings.

One "other" order (L41, session 1) agrees with the common one in 68% of trials, inside the limit of 70% fixed beforehand. Without it, test 3's "other orders" score is 66.7%.

## The muscle finding
Looked at afterwards, from saved answers, so treat it as a clue.
- 8 of 43 people have forearm muscles that give the hand away in over 70% of trials (90% on average).
- The brain model does not appear to follow the muscles: 66.5% where muscles guess right and 66.7% where they guess wrong, difference -0.2 [-3.7, +3.2]. Scores across people are nearly unrelated (correlation 0.06).
- In the 7 people whose muscles gave nothing away (55% or less), it still scores 63.3% [56.9, 68.9]. That is few people; the widened range starts at 53.7%.
- **It can't be settled here.** Small real movements also change brain signals, and a forearm sensor can miss some. PhysioNet has no muscle recordings, so the same doubt applies there and cannot be checked.

## How the shared order was handled
No OpenBMI recording was scored by a model trained on its own order. In rehearsal, answers driven only by slow drift fooled the usual method 28% of the time and made-up orders 3.2%. With strong drift and no brain signal, the usual method reported 55.8% [54.0, 57.4]; ours stayed at chance.

## What it means
- The signal looks general: a different country, headset and screen, and no new training. That is encouraging for a helmet.
- More people of this kind probably won't lift us much past 65%. The limit may be this simple model, 8 sensors or the signal itself. We have not tested which.
- 65-67% is one answer per trial with the cue time known. It is not live control, where the two-stage decoder still fails.

## Suggested next step, not approved
Stop collecting public left/right data and settle the recording protocol for our own headset, with forearm muscle and eye sensors included.

## Limits
- PhysioNet's 83 people have now been used in eight experiments.
- OpenBMI has only 12 different orders, so it carries less certainty than 43 people suggests.
- That nobody took part in both datasets is assumed.
- Both scores come from development people. Neither holdout has been used.

## Trace
Config `configs/fair_v1.json` (SHA-256 `8dd27617...9c8cf`), code `scripts/run_fair.py`, seed 20261227, outputs `results/fair_v1/`. Separate recount `scripts/recount_fair.py`: every score matched. 183 tests pass; 14 of 14 planted bugs caught, one only after a sharper test. In `summary.json`, left/right recalls for "others" are blank because some people have no such recording; the recount has them.
