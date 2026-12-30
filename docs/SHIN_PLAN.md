# Shin2022 dry-electrode tests: plan as approved

**Approved by the research lead 2026-12-29:** tests 1, 3 and 4 below. Test 2 (adding Shin2022 to the training data) was left out. The research lead asked for special attention to longer calibration and to how our model transfers to dry electrodes.
Details marked † were fixed by Claude while writing the code, before any score was seen.

## Data
- 8 development people. D03 and D07 are never opened, nor is any PhysioNet or OpenBMI holdout person.
- **Nine runs are left out** (`configs/shin_exclusions.json`): seven are byte-for-byte copies of another run, so keeping them would count trials twice and could put the same trial in both practice and scoring. Two probably belong to someone else (dated weeks before that person's other runs, and most similar to other people's), possibly even a holdout person.
- 79 runs stay, ordered by the time stored in each file, not by name.
- Only first-of-pair trials are scored. Trials with under 1.5 s of steering are left out and counted.

## Method (nothing is tuned on Shin2022)
- Sensors: **centre nine** (F3 Fz F4 C3 Cz C4 P3 Pz P4), the headline. Unicorn eight alongside.
- Same decoder as before: six bands from 8 to 30 Hz, filters forward in time only, label-free alignment (population counts as 10 trials), CSP and LDA. Trained on PhysioNet's 83 development people, first-of-pair.
- Window: 0.5 to 2.5 s after steering starts, or until steering ends if earlier.
- Alignment uses only complete earlier left/right pairs of the same person.
- **Gate:** the centre-nine decoder must reach 60% on PhysioNet (person-grouped folds, recordings 2 and 3†), or we stop.

## Test 1: PhysioNet decoder on dry electrodes, no Shin2022 training
Works only if all hold: the 1.5 times wider range is above 50%; an exact sign-flip test over the 8 people gives p at most 0.05; removing eye signals costs less than 3 points; and before the target appears the ordinary 95% range includes 50% or lies below it.

## Test 3: practice with earlier runs
- Practice on the first 2 or 4 runs, then score run 5 onward, the same runs every time. **Added for longer calibration†:** also the first 6 runs, with 0, 2, 4 and 6 all scored on run 7 onward. A run is about 4 minutes.
- No practice; wearing it only (alignment, no labels); labelled practice (the same alignment, plus tuning LDA toward the labels). Alignment is frozen before scoring starts. Letting it keep updating is secondary.
- Tuning strength fixed at 10†, the value chosen in most folds of calibration v1.
- **Main comparison†:** labelled minus wearing-only after 4 runs, the same rule as calibration v1: the wider range is above zero, removing eye signals costs under 3 points, and labels still lead without eye signals.
- Secondary, exact tests, Holm-corrected†: labels at 4 against no practice, labels at 4 against 2, labels at 6 against 4, wearing-only at 4 against none.
- Scrambled practice labels (200 times). Practice on pre-target windows must score near 50%.

## Test 4: steering as a replay
- The centre-nine live decoder, trained on PhysioNet, is streamed through every recording with the live code. No Shin2022 labels.
- Pretend cursor†: speed is the decoder's evidence divided by its typical size on PhysioNet, so typical steady evidence reaches a side in 2 s. Half and double speed are also shown.
- Every first-of-pair trial counts, however short. Outcomes: correct side, wrong side, timed out at 6 s, or **cut short** because the recording ended when the original cursor finished.
- False moves: the same cursor during the 3 s rests, restarting in the middle after each hit, against the same count during steering.
- No pass or fail. People reacted to the original cursor, so this is not live control.

## Controls
- Eye signals: what Fp1 and Fp2 predict is subtracted. Weights come from other people, without labels. D08 is skipped, as its Fp1 is broken.
- Target-only: the last 1.5 s before steering starts. Before the target: the 2 s before it appears.
- Forehead alone (slow Fp1 minus Fp2 signal), trained on the other Shin2022 people as a control only. Back of head alone (Pz PO7 Oz PO8), trained on PhysioNet.
- The original cursor's direction alone, and whether our decoder does worse when that cursor went the wrong way.
- Repeat without the five kept runs that lost wireless data.

## Limits set in advance
- Eight people: only differences of about 5 points or more can be clear.
- Lab, people, task and feedback differ as well as the electrodes, so a low score would not prove dry electrodes are the cause.
- Practising on the first 2 runs also leaves a longer gap before scoring than practising on 4 or 6.
- After the report: **stop for review.**
