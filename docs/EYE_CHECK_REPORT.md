# Eye check: does baseline v1 read the eyes?

**Run once, 2026-12-27**, with settings locked beforehand (`configs/eye_check_v1.json`, SHA-256 `ba1dff2b…6abd35`; plan in `EYE_CHECK_PLAN.md`). 83 development people, first-of-pair trials, baseline v1 folds. Balanced accuracy; brackets are 95% bootstrap ranges over people. Figures come from `results/eye_check_v1/`. The holdout was not touched.

## Answer
**The baseline does not depend on the eyes, but the eyes do give the answer away.**

| Primary measure | Result |
|---|---|
| Movement-8, uncleaned | 61.1% [58.4, 63.8] |
| Movement-8, eye signals removed | **61.0% [58.2, 63.8]**, p = 0.005 (200 shuffles, highest 53.0%) |
| Paired change | **-0.1 points [-1.3, +1.1]** |
| Outcome under the agreed rule | **Mostly movement.** The whole range is inside the 3-point line |

## Eyes alone: 81.7% [78.9, 84.5]
Three left-minus-right signals from the forehead and temples, below 4 Hz, beat every brain model here. 81 of 83 people scored above 50%. The likely reason is that people look toward the target. [I] Slow brain responses to the target could contribute. [H]

## Other results

| Model | Before | After | Paired change |
|---|---|---|---|
| Unicorn, eyes removed | 59.6% | 60.7% | +1.1 [-0.3, +2.3] |
| 58 electrodes, eyes removed | 61.4% | 61.1% | -0.3 [-1.3, +0.8] |
| Movement-8, back signals removed (control) | 61.1% | 60.5% | -0.7 [-2.1, +0.9] |
| 58 electrodes, back signals removed (control) | 62.0% | 60.4% | -1.6 [-2.9, -0.3] |
| Forehead, movement signals removed | 55.1% | 57.2% | +2.1 [+0.4, +3.8] |

- **Agreement.** The baseline was no more accurate on trials the eye model got right: -1.7 points [-7.4, +3.9] for movement-8 and -2.4 [-8.1, +3.6] for all 64 (78 people with both kinds of trial).
- **Forehead.** Removing movement-area signal did not lower its score, so spread from the movement area is not supported. The forehead's 55.1% more likely comes from the eyes. [I]

## What this does not show
- Cleaning is a fixed linear subtraction and the eye signals are estimates. It shows the eyes are not needed, not that they never contributed.
- Attending to one side of the screen changes brain rhythms too, mostly toward the back of the head. Removing eye signals cannot rule that out. The back electrodes' low score (52.6%) suggests a small role at most. [I]
- The result covers baseline v1 only. It does not carry over to new models.

## Consequence for later models
A flexible model given forehead electrodes or frequencies below 8 Hz could reach about 80% by reading the eyes. This may help explain some published scores near 80% on this dataset, but that is untested. [H] **Proposed for every later model:** inputs limited to 8-30 Hz, movement-area electrodes in the headline, and this eye check repeated.

## Descriptive note
`eye_features.npy` holds the eye-only inputs. No model or threshold was changed after seeing results.
