# Plan: is the baseline reading eyes or movement?

**Status: APPROVED by the research lead 2026-12-27**, including the 3-point line, with one addition: report the paired confidence interval for the accuracy change. Results get reviewed together before any model is improved. Development people only (83), first-of-pair trials, same 10 folds, windows and causal filtering as baseline v1.

## Why
Baseline v1 scored 61.8%, but forehead electrodes scored 55.1% and slow waves 57.3%. The target appears on the left or right of the screen, so a glance could give the answer away. The dataset has no eye electrodes, so the eyes must be estimated from the forehead and temples.
Baseline v1's eye test measured only the *strength* of slow waves. A glance left and a glance right differ mainly in *sign*, so that test may have understated eye information. [I]

## Two explanations to separate
- **Eyes:** people glance at the target, and the forehead picks it up.
- **Spread:** movement-area signal reaches the forehead through the scalp.

## Steps
0. **Check the tools first, on made-up signals.** Add fake left/right glances to noise: the eye model must find them and the cleaning must remove them. Add a fake movement signal: the cleaning must leave most of it. Also confirm the recordings still contain slow signals; if not, step 1 cannot work and I will say so.
1. **Eye-only model.** Use left-minus-right differences (AF7-AF8, F7-F8, Fp1-Fp2), 0.5-4 Hz, keeping the sign, averaged in 0.25 s steps from the cue to 2.5 s, with the same shrinkage LDA. How well do the eyes alone tell left from right?
2. **Clean and rerun.** Subtract from every other electrode the part predicted by those three eye signals (broadband, before band filtering), with weights fitted without labels on training people only. Rerun the 64-electrode, movement-8 and Unicorn models without the six eye electrodes as inputs. For a fair comparison, also rerun them uncleaned without those six.
3. **Control for over-cleaning.** Repeat step 2 using three left-minus-right pairs from the back of the head (PO7-PO8, PO3-PO4, O1-O2). Any cleaning removes some real signal; this shows how much.
4. **Reverse test.** Subtract movement-area signal from the forehead electrodes and rerun the forehead model. If its 55.1% disappears, spread is likely. If it stays, eyes are likely.
5. **Agreement.** Compare baseline v1's accuracy on trials where the eye-only model was right and where it was wrong. If the baseline leans on the eyes, it will do clearly better when they were right.

## Decision rule, fixed in advance
Main measure: movement-8 after cleaning, with 200 label-shuffled reruns.

| Outcome | Rule | Next |
|---|---|---|
| Mostly movement | Beats chance and drops less than 3 points against its uncleaned match | Go on to better models |
| Mixed | Beats chance but drops 3 points or more | Go on, with cleaned data as the headline |
| Mostly eyes | Does not beat chance | Stop and rethink |

The 3-point line is a judgement, about the size of baseline v1's margin of error. Every step is reported whatever it shows. Steps 1-5 other than the main measure are secondary, with Holm correction.

## Limits
Forehead electrodes record both eyes and brain, so no cleaning is perfect. This can show the eyes are not needed for the score. It cannot prove they never helped. A headset study should record the eyes directly.

## After this: improving the model (each needs its own approval)
Change one thing at a time, on the same people and folds, and keep every result.
1. **Line people up, without labels.** Rescale each person's signal to a common reference, using only their earlier trials so it would work live.
2. **Small MLP** on the same 24 features, against LDA.
3. **Compact neural network** (EEGNet type) on the signal itself, 8-30 Hz.
4. **Personalise.** Adapt the population model with a person's first recording, test on their later ones.

## Details fixed before any real score was seen (2026-12-27)
Locked in `configs/eye_check_v1.json`.
- **Paired change:** cleaned minus uncleaned score for each person, averaged over the 83, with a 95% bootstrap range over people. The outcome uses the average change; if the range crosses 3 points, the report says so.
- **Cleaning weights** come from 0.5-30 Hz signal for eye and back cleaning. The reverse test uses 8-30 Hz, where the movement rhythm lives.
- **Eye-only model:** each eye signal is divided by its typical size in that recording and capped at 6 times that size, which limits blinks. No labels are used.
- **Back-of-head control:** movement-8 and the 58 electrodes left after removing the six back ones. Unicorn is skipped because two of its electrodes are back references.
- **Agreement:** compared within left and within right trials separately, so a shared preference for one side cannot create it.
- **Tests:** eight secondary tests, Holm-corrected. Comparisons between models use a paired Wilcoxon test and are approximate.
- **Tool checks:** on made-up signals the eye model found signed glances, cleaning removed eye activity and kept movement signal, and three deliberate bugs were caught. A noise rehearsal gave no false alarms.
- **Slow signals exist:** 0.5-4 Hz is about 40 times stronger per hertz than 8-30 Hz at Fp1 and Fp2 (14 people, no labels used).
