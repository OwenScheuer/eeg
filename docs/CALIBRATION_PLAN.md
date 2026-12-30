# Plan: how much calibration does a new person need?

**Question:** how does accuracy grow with minutes of a new person's data, and do they need to do labelled practice or just wear the headset?
**Approved by the research lead 2026-12-28**, including both points at the end. Text below is as approved.
Nothing here has been run. Settings and code are locked before any score is seen.

## Setup
- 83 development people, same 10 folds, 8 movement sensors, 8–30 Hz, causal filter, 0.5–2.5 s window. The 20 holdout people are never downloaded or opened.
- **Model: LDA only,** since neither neural network beat it. Only the calibration changes.
- **Always scored on recording 3,** first-of-pair: 664 trials, 8 per person. Calibration comes only from recordings 1 and 2.
- **Amounts:** 0, 2, 4, 7 and 14 left/right pairs, about 0, ½, 1, 2 and 4 minutes, always the pairs just before recording 3.

## Two curves, reported separately
1. **Just wearing it:** alignment from those pairs, no labels used.
2. **Labelled practice:** the same alignment, plus tuning LDA on the labels, held close to the population model.
- Both are frozen before recording 3 starts, so the amount stays exact. Letting alignment keep updating during recording 3 is a secondary check.
- Tuning strength is chosen for each amount, only inside the training people.

## Safeguards and controls
- Tests check that changing recording 3 never changes the calibration, and that unused pairs have no effect. The earlier personalized LDA must be reproduced exactly.
- For every point: remove eye signals and rescore, check agreement with the eye-only model, and repeat before the cue, which should score near 50%.
- Scrambled calibration labels at every amount. The Unicorn layout is secondary.

## Decision rule
- **Primary test:** labelled practice minus just wearing it, both with 4 minutes. Labels count as worth it only if the whole 95% paired interval is above zero, removing eye signals costs under 3 points, **and** labels still lead with eye signals removed from both.
- Secondary, Holm-corrected: 4 minutes against 0 for each curve, and 4 against 2 with labels.
- If labels don't win, the headset plan stays label-free. I won't name a "best" number of minutes unless the intervals support it.

## Steps
1. Write tests first, then the code. Plant bugs, and rehearse on noise and on a made-up signal.
2. Lock settings, run once, recount the main result separately.
3. Report, add the curves to the demo page, update the journal, then **stop for review**.

## What to expect
- With 8 scored trials per person, gains under about 2–3 points may stay unclear.
- We only have 4 minutes per person, so this can't show what 10 or 20 would do. If the curve is still rising, that argues for recording our own longer sessions.
- We've already seen a hint: for the MLP, two recordings beat one by 1.8 points, not settled. These 83 people have been reused, so any win still needs confirming.

## Please confirm
- Scoring on recording 3 only. It gives a fair curve up to 4 minutes, but half the scored trials of last time.
- Approval covers steps 1–3, including fitting these LDA models on the 83 development people.

## Details fixed before any real score was seen (2026-12-28)
Locked in `configs/calibration_v1.json`.
- **Pairs.** Trial 15 of each recording has no partner, so it is never used for calibration. Seven pairs are recording 2; fourteen are recordings 1 and 2.
- **Population model.** The standard aligned LDA, identical for every amount. Only the new person's alignment and tuning change.
- **Alignment.** The population average still counts as 10 trials. With 0 pairs, only the population average is used, so both curves start at the same point.
- **Tuning.** Same method and six pull strengths as personalization v1, chosen per amount on movement-8 with 3 inner splits, scored on the inner people's recording 3. Controls reuse those strengths.
- **Scrambled labels.** 200 shuffles at each amount, movement-8.
- **Secondary tests (Holm):** wearing it 4 minutes over 0, labelled 4 over 0, labelled 4 over 2.
- **Checks.** Thirteen new tests caught seven deliberate bugs. A full noise rehearsal gave no win (all scores 46% to 51%). A made-up signal that differs between people was found, rising with the amount of labelled practice (57% to 97%), with scrambled labels near 51%.
