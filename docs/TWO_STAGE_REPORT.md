# Two-stage decoder: results

**Run once, 2026-12-28. 83 development people. Plan: `TWO_STAGE_PLAN.md`. Stopped for joint review. The 20 holdout people were not downloaded or opened.**

## The short version
- **It does not pass.** The correct hand closed in 6.4% of scored trials. The bar was 25%, and live v1 got 8.1%.
- **The new detector is better, but only a little:** it ranks imagining above rest 73.4% of the time, up from 70.5%.
- **That didn't turn into control.** It made fewer mistakes, but also acted less.
- **A correction to the live v1 report.** It said the bottleneck was knowing *when*, not *which hand*. Both are bottlenecks: in 40% of trials the detector opened but the side stayed unclear.

## The agreed test (movement-8, first-of-pair trials)

| Line | Bar | Result | Met? |
|---|---|---|---|
| Correct activations | at least 25% | **6.4%** [4.8, 8.2] | No |
| Gain in correct over live v1 | whole range above 0 | -1.7 points [-3.1, -0.4] | No |
| Wrong hand | at most 8% | 1.5% [0.9, 2.2] | Yes |
| Missed intentions | at most 70% | 92.1% [90.1, 93.9] | No |
| False activations per minute of rest | at most 2 | 1.12 [0.81, 1.51] | Yes |
| Median time to a correct activation | at most 2.5 s | 2.78 s | No |
| Condition 1: eye signals removed | at least 20%, beats v1 | 7.1%, -1.8 points [-3.2, -0.4] | No |
| Condition 1: back signals removed | at least 20%, beats v1 | 6.3%, -2.5 points [-3.6, -1.2] | No |
| Condition 2: movement beats back sensors | whole range above 0 | +11.6 points [+8.7, +14.6] | Yes |

Verified: a separate recount from the raw updates gave the same numbers, and live v1 was reproduced exactly inside this run.

**Ranges.** On pure noise our 95% ranges came out about 1.5 times too narrow, so a pass also had to survive widening them 1.5 times. The drop against v1 does not survive it on movement-8 [-3.7, +0.2], so "no better" is safe to say, and "worse" is not.

## Step 1: the detector alone
How often an imagining period scores above a rest period (50% is chance):

| Sensors | Old detector | New detector | Change |
|---|---|---|---|
| Movement-8 | 70.5% | **73.4%** | +2.9 [+1.9, +3.9], widened [+1.4, +4.4] |
| Eye signals removed | 70.8% | 73.4% | +2.7 [+1.7, +3.7] |
| Back signals removed | 69.5% | 73.0% | +3.4 [+2.5, +4.4] |
| 8 back sensors only | 61.5% | 61.8% | +0.3 [-0.7, +1.4] |

The gate opened. The gain appears on the movement sensors and not on the back ones, and removing eye or back signals does not remove it.

## Step 2: one change at a time

| | Live v1 | + new detector | + new decision stage |
|---|---|---|---|
| Correct hand first | 8.1% | 6.9% | 6.4% |
| Wrong hand first | 2.8% | 2.3% | 1.5% |
| No hand closed | 89.0% | 90.9% | 92.1% |
| Correct minus wrong | +5.3 | +4.6 | +4.9 |
| False activations per minute of rest | 1.67 | 1.09 | 1.12 |
| Median time to correct | 2.65 s | 2.83 s | 2.78 s |

**The comparison isn't quite level.** Live v1 chose its settings before the stricter counting of false activations, so it runs looser. Under the old counting it scores 1.30.

**Where the misses go (two-stage):** 49% not detected, **40% detected but side unclear**, 3% hand already closed from before.

**People differ.** 5 of 83 reached 25% correct, and 29 had no correct activation at all.

## Could better settings have saved it? No
*After-the-run analysis on the scored people, so these are optimistic limits, not results* (`results/two_stage_v1/limits.json`, 560 settings):

| False activations allowed per minute | Live v1 | Two stages |
|---|---|---|
| 2 | 11% correct, 7% wrong | 13% correct, 7% wrong |
| 4 | 20% correct, 8% wrong | 24% correct, 14% wrong |
| 6 | 29% correct, 17% wrong | 31% correct, 18% wrong |

Reaching 25% correct would take more than 4 false activations a minute. The detector opens in 41% of trials but also in 21% of rests, so the system has to demand strong hand evidence to stay quiet, and that evidence is rarely there.

## Is it reading the screen?
**Evidence against**
- The movement sensors clearly beat the back ones, and removing back signals changed little.
- The detector does not fire as the target appears or disappears. Its openings rise from 2.7 per minute to a peak of 11.2 at 2.5 to 3 s after the cue, then fall slowly after the target goes.
- In the one-minute eyes-open rest, false activations were about the same as between trials: 1.02 per minute [0.75, 1.33].

**What stays open.** The back sensors alone still reach 61.8%, so the back of the head does carry some difference. A target is always showing during imagining and never during rest, and no analysis of this dataset can undo that. `RECORDING_PROTOCOL_DRAFT.md` describes recordings that could.

## What this means
- **Verified:** adding strength relative to the person's recent past helps detection a little, without labels.
- **Verified:** with these 8 sensors, these simple models and no personal practice, the agreed level of control is out of reach on this data, even with hindsight settings.
- **Interpretation:** more decision rules won't fix this. The evidence itself is too weak in most people.
- **Not tested:** more sensors, labelled personal practice in the live system, feedback training, or other models.

## Limits
- These 83 people have now been used for seven experiments.
- Live v1's settings and the new ones were chosen under slightly different counting, as noted above.
- Earlier reports used ranges that this noise test suggests can be too narrow. Results that only just cleared zero deserve extra caution. Their numbers are unchanged.

## Changes made along the way, all before the results they affect
- Ranges widened 1.5 times for passing, after the noise test and before step 1.
- A hand left closed into rest now counts as a false activation, after a rehearsal showed it could hide, and before step 2.

## Checks
146 tests pass, 35 of them new. All 27 deliberate bugs were caught; one was missed at first, so its test was sharpened. Noise rehearsals found no control, and made-up signals were found. Live and offline calculations agreed to within rounding.

**Seeing it:** double-click `Live hand control.command` and choose "Two stages". "Side unclear" half-curls both hands.

**Traceability:** configs `configs/detector_v1.json` (sha256 `5db39488...4c9d39`) and `configs/two_stage_v1.json` (`adb57cfc...fd206e`), raw output in `results/detector_v1/` and `results/two_stage_v1/`, code hashes in the configs, folds and seed as in baseline v1.
