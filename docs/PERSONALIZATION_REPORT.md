# Alignment, a small MLP and personalization

**Run once, 2026-12-27**, with settings locked beforehand (`configs/personalize_v1.json`, SHA-256 `f900c055…04fcde7`; plan in `PERSONALIZATION_PLAN.md`). 83 development people, 8 movement electrodes, 8-30 Hz. All headline scores use the same 1,328 first-of-pair trials from recordings 2 and 3. Balanced accuracy; brackets are 95% bootstrap ranges over people. Figures come from `results/personalize_v1/`. The holdout was not touched.

## Answer
**Alignment is the clear gain. Personalization passes the agreed rule, but only just, and the evidence for it is weak. The MLP did not beat the simple model on the movement electrodes.**

| Step | Score | Change from the step before |
|---|---|---|
| *Calibration-free* | | |
| 1. Baseline | 61.2% [58.2, 64.1] | |
| 2. + Alignment | 64.8% [61.7, 67.8] | **+3.6 [+1.6, +5.8]**, corrected p 0.005 |
| 3. + MLP | 64.7% [61.6, 67.7] | -0.1 [-1.6, +1.4] |
| *Personalized with recording 1* | | |
| 4. + Fine-tuning | **66.6% [63.3, 69.9]** | **+1.9 [+0.2, +3.7]** (primary) |

Left and right for step 4: 68.9% and 64.4%. 70 of 83 people scored above 50%. From baseline to step 4 the change is +5.5 [+2.9, +8.1] (computed afterwards, not a planned test).

## Primary test: a gain under the rule, with weak support
The range excludes zero and the model passes the eye check, so it counts. Four results argue for caution:
- **It shrinks when eye signals are removed:** +0.4 [-1.5, +2.4]. Both models kept their scores (67.3% and 66.9%); the gap between them closed.
- **It does not appear with the Unicorn layout:** +0.3 [-1.4, +1.9].
- **Shuffled calibration labels averaged 65.5%** (200 shuffles, highest 67.4%) against 66.6% with true labels, p = 0.050. That is about 0.8 points above the untuned MLP without any correct labels, so the true labels account for only about 1.1 points.
- 35 people improved, 28 did not change and 20 got worse.

## What the personalization controls show
- **LDA personalized the same way:** 66.5%, level with the MLP (difference +0.1 [-1.5, +1.7]). The MLP is not needed on these features.
- **Recording 1 only, no population model:** 58.3%. The population model adds +8.3 [+4.5, +12.2], corrected p < 0.001.
- **More calibration (recordings 1 and 2, scored on 3):** 67.5% against 65.7% on the same trials, +1.8 [-0.2, +4.0]. Not settled.
- **Cold start (recording 1, no calibration, 82 people):** baseline 61.4%, aligned 62.5%, MLP 61.6%.

## Unicorn layout (secondary)

| Step | Score | Change |
|---|---|---|
| Baseline | 59.8% | |
| + Alignment | 61.9% | +2.1 [-0.4, +4.6] |
| + MLP | 63.8% | +1.9 [+0.5, +3.4] |
| + Fine-tuning | 64.1% | +0.3 [-1.4, +1.9] |

These changes were not corrected for multiple comparisons. With recordings 1 and 2 for calibration it reached 66.3% on recording 3, +3.1 [+1.1, +5.3].

## Eye and timing controls
- **Every model passed the eye check on both layouts.** The largest average loss after removing eye signals was 0.8 points. For the personalized MLP the change was +0.7 [-0.9, +2.2]. Alignment's gain held at +4.2 [+2.2, +6.3].
- **Agreement:** no model was reliably better on trials where the eye-only model was right.
- **Before the cue:** all models scored 48.5% to 52.3%, and every range includes 50%.

## Limits
- Alignment and fine-tuning were tested within one session per person. Another day, with the headset refitted, may behave differently.
- 16 scored trials per person is few, so individual scores are noisy.
- The same 83 people have now been used for several experiments. The holdout remains the only clean final test.
- The eye check has the limits listed in `EYE_CHECK_REPORT.md`.
