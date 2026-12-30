# How much calibration does a new person need?

**Run once, 2026-12-28**, with settings locked beforehand (`configs/calibration_v1.json`, SHA-256 `0e1dedfa…aa1ba1a`; plan in `CALIBRATION_PLAN.md`). 83 development people, 8 movement electrodes, 8-30 Hz, aligned LDA. Every score uses the same 664 first-of-pair trials from recording 3. Balanced accuracy; brackets are 95% bootstrap ranges over people. Figures come from `results/calibration_v1/`. The holdout was not touched.

## Answer
**Labelled practice did not pass the agreed rule, so the headset plan stays label-free.** Four minutes of it scored 2.3 points above just wearing the headset for the same time, but the range just includes zero. **This data does not settle how many minutes are needed.**

| Pairs (about) | Just wearing it | Labelled practice | Labels add |
|---|---|---|---|
| 0 | 60.1% [56.3, 63.9] | 60.1% (same model) | |
| 2 (½ min) | 61.2% [57.6, 64.9] | 63.0% [59.3, 66.6] | +1.7 [-0.3, +3.9] |
| 4 (1 min) | 62.3% [58.8, 66.0] | 63.4% [59.4, 67.4] | +1.0 [-1.4, +3.6] |
| 7 (2 min) | 62.9% [59.1, 66.7] | 64.5% [60.4, 68.7] | +1.6 [-1.2, +4.5] |
| 14 (4 min) | 62.7% [58.7, 66.6] | 65.0% [60.7, 69.2] | **+2.3 [-0.2, +4.9]** |

Left and right at 4 minutes: just wearing it 61.1% and 64.3%; labelled 65.1% and 64.9%. These scores are not comparable with earlier reports, which also scored recording 2.

## Primary test
| Condition | Result | Met? |
|---|---|---|
| Whole range above zero | +2.3 [-0.2, +4.9] | **No** |
| Loses less than 3 points without eye signals | +0.3 [-1.8, +2.3] | Yes |
| Still leads with eye signals removed from both | +1.8 [-1.0, +4.6] | Yes |

A separate recount from the raw predictions, sharing no code with the experiment, matched.

## Secondary tests (Holm-corrected)
| Test | Change | p |
|---|---|---|
| Labelled, 4 minutes over 0 | +5.0 [+1.3, +8.6] | **0.03** |
| Just wearing it, 4 minutes over 0 | +2.7 [-0.4, +5.7] | 0.12 |
| Labelled, 4 minutes over 2 | +0.5 [-2.0, +3.0] | 0.40 |

- **Calibration with labels beats none.** That gain combines alignment and labels, and this experiment cannot firmly credit either one alone.
- **No clear gain after 2 minutes on the movement electrodes,** but a further gain of up to about 3 points is not ruled out.

## Scrambled labels
| Pairs | True labels | Scrambled average | p |
|---|---|---|---|
| 2 | 63.0% | 61.0% | 0.055 |
| 4 | 63.4% | 61.9% | 0.095 |
| 7 | 64.5% | 61.4% | 0.005 |
| 14 | 65.0% | 59.7% | 0.005 |

These p-values are not corrected. Correct labels clearly beat wrong ones at 2 and 4 minutes, so tuning does learn something personal. That is a different question from the primary test: scrambled labels can harm the model, so beating them does not prove labels beat no labels.

## Letting alignment keep updating (secondary, uncorrected)
Without any calibration, updating during recording 3 raised the score from 60.1% to 62.9%, +2.8 [+0.2, +5.5], about level with 4 minutes of wearing it first. After 4 minutes it added only +0.6 [-0.5, +1.8]. The gain did not appear with the Unicorn layout (-0.2 [-2.7, +2.2]).

## Unicorn layout (secondary, uncorrected)
| Pairs | Just wearing it | Labelled |
|---|---|---|
| 0 | 60.4% | 60.4% |
| 2 | 60.7% | 62.6% |
| 4 | 61.7% | 64.1% |
| 7 | 61.6% | 63.4% |
| 14 | 61.5% | **66.7%** |

At 4 minutes labels added +5.1 [+2.0, +8.3], and 4 minutes beat 2 by +3.3 [+1.1, +5.5]. With eye signals removed from both, the label gain fell to +1.8 [-1.6, +5.4]. This is the second experiment to hint that the headset layout benefits from tuning, but it is still a lead, not a finding.

## Eye and timing controls
- **Eye removal:** no point on either layout lost more than 0.6 points on average.
- **Agreement with the eye-only model:** on the movement electrodes, no point did better when the eyes were right. On the Unicorn, 2 minutes of wearing it just did (+11.7 [+0.0, +23.4]) and most other points lean that way, so eye influence is not fully excluded there.
- **Before the cue, one point was off.** Movement electrodes with 2 labelled pairs scored 54.1% [50.5, 57.7], when it should be near 50% (53.8% [50.2, 57.4] with updating). The other pre-cue ranges include 50%, and more calibration did not raise it (48.6% at 14 pairs). One or two misses among this many related checks can be chance, but a small leak at that setting is not excluded. Treat the ½-minute labelled score with caution; it plays no part in the primary test.

## Limits
- Eight scored trials per person makes every range about 2.5 to 4 points wide on each side.
- Four minutes is the most this dataset allows from these recordings. It cannot show what 10 or 20 minutes would do.
- Calibration and scoring happened in one session. A headset refitted on another day may need more.
- The same 83 people have now been used for five experiments.
- The eye check has the limits listed in `EYE_CHECK_REPORT.md`.

## Checks
All 91 tests pass and caught seven deliberate bugs. Rehearsals found nothing in noise and found a made-up personal signal. Earlier aligned and personalized LDA predictions were reproduced exactly.

## Update 2026-12-28: the pre-cue result
The 54.1% was investigated before the live replay was built. It is consistent with chance: the best of 36 related checks was this strong in 22% of scrambled runs, and no tested leak explained it. This is not proof. The results above are unchanged. Details are in `RESEARCH_JOURNAL.md` (2026-12-28, pre-cue check).
