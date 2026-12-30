# EEGNet against aligned LDA

**Run once, 2026-12-27 to 28**, with settings locked beforehand (`configs/eegnet_v1.json`, SHA-256 `1f33ec56…2e09aa`; plan in `EEGNET_PLAN.md`). 83 development people, 8 movement electrodes, 8-30 Hz. All headline scores use the same 1,328 first-of-pair trials from recordings 2 and 3. Balanced accuracy; brackets are 95% bootstrap ranges over people. Figures come from `results/eegnet_v1/`. The holdout was not touched.

## Answer
**EEGNet did not win under the agreed rule, so aligned LDA stays the standard.** It scored 1.8 points higher on average, but the range includes zero. This does not show that the two are equal: the range allows anything from slightly worse to about 4 points better.

| | Aligned LDA | EEGNet | Change |
|---|---|---|---|
| **Calibration-free** (primary) | 64.8% [61.7, 67.8] | 66.6% [63.1, 70.1] | **+1.8 [-0.6, +4.3]** |
| **Personalized with recording 1** | 66.5% [63.2, 69.7] | 66.3% [62.6, 69.9] | -0.3 [-3.2, +2.5] |

Left and right: calibration-free EEGNet 67.4% and 65.8%; fine-tuned 68.5% and 64.0%; aligned LDA 64.6% and 65.0%.

## Primary test
| Condition | Result | Met? |
|---|---|---|
| Whole range above zero | +1.8 [-0.6, +4.3] | **No** |
| Loses less than 3 points without eye signals | +0.4 [-0.9, +1.7] | Yes |
| Still leads with eye signals removed from both | +0.9 [-1.5, +3.3] (67.0% vs 66.0%) | Yes |

45 people did better with EEGNet, 10 the same and 28 worse. A separate recount from the raw predictions, sharing no code with the experiment, gave the same scores and +1.8 [-0.7, +4.3].

## Fine-tuning
- **It did not help EEGNet on the movement electrodes:** -0.3 [-2.6, +1.8] against the calibration-free network.
- **Scrambled calibration labels** averaged 65.7% over 20 shuffles (64.7% to 67.2%), against 66.3% with the true labels. The person's labels added little.

| Secondary test | Change | Holm-corrected p |
|---|---|---|
| Fine-tuned EEGNet over personalized LDA | -0.3 [-3.2, +2.5] | 0.89 |
| Fine-tuned over calibration-free EEGNet | -0.3 [-2.6, +1.8] | 0.89 |
| Aligned over unaligned EEGNet | +1.8 [-0.4, +4.2] | 0.51 |

Alignment's benefit is therefore established for LDA, but not for EEGNet.

## Unicorn layout (secondary, not corrected for multiple comparisons)
| | LDA | EEGNet | Change |
|---|---|---|---|
| Calibration-free | 61.9% | 62.9% | +1.0 [-2.0, +4.1] |
| Personalized | 62.7% | 65.3% | +2.6 [-0.4, +5.6] |

Fine-tuning gained +2.3 [+0.1, +4.7] here, falling to +1.2 [-1.1, +3.7] with eye signals removed. It is a lead for later, not a finding: it is one of many comparisons and the movement electrodes do not show it.

## Eye and timing controls
- **Both EEGNet versions passed the eye check on both layouts.** No average score fell when eye signals were removed.
- **Agreement:** neither EEGNet version was reliably better on trials where the eye-only model was right. The movement-electrode averages lean that way (+4.8 [-2.5, +12.1] calibration-free, +7.0 [-0.9, +14.9] fine-tuned), so this is worth watching.
- **Before the cue:** EEGNet scored 49.5% to 50.9%, and every range includes 50%.

## Other results
- **Cold start (recording 1, 82 people):** EEGNet 64.5% [59.5, 68.9], aligned LDA 62.5% [57.7, 67.2].
- **Settings:** all ten folds chose the same fine-tuning strength (100). Five chose the longest training option (90 passes), the edge of the list, so longer training is untested.

## Limits
- With 83 people and 16 scored trials each, the range is about 2.5 points either side. Gains smaller than that cannot be confirmed here.
- The same 83 people have now been used for four experiments. More variants tried on them would make a chance win more likely.
- Everything was recorded in one session per person. Another day may behave differently.
- The eye check has the limits listed in `EYE_CHECK_REPORT.md`.

## Checks
All 78 tests pass after the run. Both LDA models reproduced their earlier predictions exactly. The locked code, settings and earlier results are unchanged. The run was moved to low-power cores part-way, which affects speed only; it took 4 h 44 min.
