# Are four electrodes enough? Report

2026-12-29. Run once with locked rules (`FOUR_ELECTRODE_PLAN.md`). 83 PhysioNet and 43 OpenBMI development people. No holdout person was downloaded or opened. **Awaiting review.**

## In short
- **Four electrodes did not pass.** They score 63-64%, about 2 to 3 points below our eight. The rule allowed a loss of up to 5 points with the wider range, and PhysioNet can't rule out nearly 6.
- **The loss is small but real** on OpenBMI, where even the widened range stays below zero.
- **Continuous control is not usable with four or with eight.** A correct move comes in 7% and 8% of trials.
- **Labelled practice did not clearly help** any set.

## Test 1: left or right, no practice
| Electrodes | PhysioNet | OpenBMI |
|---|---|---|
| **Eight, as usual** | 64.8% [61.7, 67.8] | 66.7% [63.4, 70.0] |
| Eight, ear reference | 64.8% | 67.7% |
| **Main four** (C3, C4, CP3, CP4) | **63.0%** [59.7, 66.3] | **64.0%** [60.8, 67.2] |
| **Backup four** (C3, Cz, C4, Pz) | **62.6%** [59.8, 65.3] | **63.4%** [60.1, 66.7] |
| Three (C3, Cz, C4) | 61.0% | 62.9% |

| Change against our eight, in points (widened range) | PhysioNet | OpenBMI |
|---|---|---|
| Main four | -1.8 [-5.9, +2.4] | -2.8 [-5.0, -0.5] |
| Backup four | -2.2 [-6.8, +2.4] | -3.4 [-6.5, -0.4] |
| Three | -3.8 [-8.2, +0.7] | -3.8 [-6.6, -1.1] |

- **Main four:** meets 60% in both datasets and passes every check. It misses only the loss limit on PhysioNet. On OpenBMI it meets that limit by a hair (see the exact numbers in `summary.json`), so treat that line as a tie.
- **Backup four:** meets 60% in both, misses the loss limit in both.
- **Label under our three outcomes: "worse" for both**, because the whole widened range is below zero on OpenBMI.
- **The ear reference costs nothing.** What is lost comes from having fewer electrodes. Using the right ear instead gives 62.4 to 64.2%, much the same.
- The second OpenBMI model (other people, other orders; reported, not judged) shows a larger loss for the main four: 63.7% against 68.2%, -4.5 [-7.0, -2.0].

## Test 2: practice (PhysioNet, scored on recording 3)
| Electrodes | No practice | Wearing it only | Labelled practice | Labels minus wearing (widened) |
|---|---|---|---|---|
| Eight, as usual | 60.1% | 62.7% | 65.0% | +2.3 [-1.5, +6.2] |
| Eight, ear reference | 62.4% | 64.6% | 64.6% | 0.0 [-4.0, +3.9] |
| Main four | 60.3% | 63.6% | 66.4% | +2.8 [-2.0, +7.6] |
| Backup four | 57.9% | 61.0% | 62.5% | +1.5 [-3.8, +6.8] |

Practice here is 14 left/right pairs, about 4 minutes. With 7 pairs, labels gave the main four +4.6 [+0.4, +8.9], but that is one of 16 comparisons and does not hold with 14 pairs, so it is a clue, not a finding. The main four's lead over the eight after practice (+1.4 [-6.0, +8.8]) is not a finding either.

## Test 3: continuous control (PhysioNet, replayed)
| Electrodes | Correct move | Wrong move | False moves per minute of rest |
|---|---|---|---|
| Eight, as usual | 8.1% | 2.8% | 1.3 |
| Eight, ear reference | 8.0% | 2.8% | 1.3 |
| Main four | 6.9% | 2.5% | 1.1 |
| Backup four | 6.7% | 2.7% | 0.9 |

No clear difference in correct moves between four and eight. All are far below the 25% we would call usable, and nothing happens in about nine trials out of ten.

## Checks
- **Eyes:** removing eye signals never cost any set accuracy that mattered (from -0.1 to +1.6 points in test 1). The models were not more often right when an eye-only model was right.
- **Before the cue:** 47.6 to 50.4%, as it should be.
- **Forearm muscles (OpenBMI):** the brain models do not follow the muscle model (main four: -2.5 [-7.7, +2.5]). Muscles alone still score 64.7%, so some people may have moved.
- **Reproduction:** our usual eight gave exactly the earlier answers in all three tests.

## What it means for buying
- **By the agreed rule, don't buy a four-channel headset.** Ask BrainBit for the price of the eight-channel Flex.
- In fairness to four: the loss is about 2 to 3 points, not a collapse. Four would still show a left/right effect.
- **The number of electrodes is not what blocks live control.** Eight good electrodes don't manage it with today's decoder, so an eight-channel headset won't either by itself.
- Four channels also leave nothing for eye or muscle sensors. Giving one up for that leaves three: 61 to 63%.

## Limits
- Lab caps with gel or similar, one lab's fit each. A real headset would probably do worse.
- The ear electrodes sit near the ear, not on it, and BrainBit's reference ear is unknown.
- These people have now been used in many experiments. Nothing here is a holdout result.
- The PhysioNet range is wide. It can't tell "2 points worse" from "no worse" or "6 worse".

## Trace
Config `configs/four_v1.json` (SHA-256 `5ecf6898...49327`), code `scripts/run_four.py`, seed 20261227, outputs `results/four_v1/`, one run of 7 minutes. Separate recount `scripts/recount_four.py`: every score matched. Full-size rehearsal on noise: 47 to 54%. The rehearsals found two scoring errors, fixed before locking: a crash on a missing comparison, and blanks from people with only one hand among their scored trials. 17 of 17 planted bugs caught, one after a sharper test.
