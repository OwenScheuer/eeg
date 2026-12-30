# Baseline plan: FBCSP + regularized LDA on PhysioNet

**Question:** can we tell imagined left from right fist in people the model has never seen, without help from trial order, eyes or the on-screen target?

**Approved by the research lead 2026-12-27**, including the three points at the end. Text below is as approved.

Nothing here has been run. All settings are fixed before any score is seen; a later change becomes a new, dated version.

## Data
- 83 development people, imagined-fist runs 4, 8 and 12. The loader refuses the 20 holdout people and the 6 excluded ones.
- **Primary: first-of-pair trials only** (1, 3, ... 15 in each run). That is 24 per person and 1,992 in total: 1,002 left, 990 right.
- Trial 15 has no partner. It counts as first-of-pair because the trial before it does not predict it.
- Some people have uneven classes (the most extreme is 18 vs 6), so training gives each person and class equal total weight.
- Nobody else is excluded and no trials are rejected. S024 is dropped only in a sensitivity check.

## Preprocessing
- **Trim** the blank padding at the end of runs. Keep 160 Hz.
- **Re-reference** to the average of only the electrodes in the layout being tested, so a small layout cannot borrow signal from electrodes it lacks.
- **Filter** into six bands: 8-12, 12-16, 16-20, 20-24, 24-28 and 26-30 Hz. The last two overlap so that all of 8-30 Hz is covered.
- **Causal filters only** (4th-order Butterworth). They never use future samples, and a live headset needs the same thing. The cost is a short delay.
- **Main window:** 0.5 to 2.5 s after the target appears. It skips the first visual response, matches earlier work on this dataset, and is short enough for live use.
- **Rest and pre-cue window:** the last 2 s before the target. For this control, the recording is cut at the target before filtering, as agreed.
- **No** per-trial baseline subtraction, and no trial number, run number or time inputs.

## Model
- **FBCSP** ([Ang et al. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3314883/)): finds electrode combinations whose strength differs between classes, separately in each band.
- Four spatial filters per band (two per class) give 24 log-power features. Four also fits an 8-electrode layout.
- Each trial's covariance is scaled by its total power, which handles large amplitude differences between people without using their other trials.
- **Change from standard FBCSP:** no feature-selection step. 24 features are few for about 1,800 training trials, and skipping it removes a tuning choice.
- **LDA** with automatic (Ledoit-Wolf) shrinkage and equal class priors. No settings are tuned, so no inner tuning loop is needed.

## Evaluation
- **10-fold cross-validation grouped by person** (about 75 train, 8 test). Folds are drawn once from IDs and locked, and every model uses the same ones.
- Spatial filters, feature scaling and LDA are fitted on training people only.
- **Main score:** balanced accuracy per person, averaged over the 83. Also reported: left and right accuracy, a confusion matrix, and every person's score.
- **Uncertainty:** 95% interval from resampling people 10,000 times.
- **One primary test:** 64 electrodes, first-of-pair, above 50%, using 200 full reruns with labels shuffled within each person. Everything else is secondary, with Holm correction where tested.

## Separate analyses
- **All-trials model:** trained on all 45 trials per person, scored separately on first-of-pair and second-of-pair trials.
- **Rest vs imagery:** each first-of-pair trial against its own preceding rest, always in the same fold.
- **Left/right/rest:** one-versus-rest FBCSP, with accuracy for each class. It never replaces the two separate scores.

## Electrode comparisons
- All 64.
- Unicorn: Fz, C3, Cz, C4, Pz, PO7, Oz, PO8.
- Custom movement set: FC3, FC4, C3, Cz, C4, CP3, CPz, CP4.

## Cheating checks
- **Front only:** Fp1, Fpz, Fp2, AF7, AF3, AFz, AF4, AF8.
- **Back only:** PO7, PO3, POz, PO4, PO8, O1, Oz, O2. Both have 8 electrodes, so they compare fairly with the 8-electrode movement set.
- **Before the target:** same model on the pre-cue window. First-of-pair should be near 50%; second-of-pair may be higher through carry-over.
- **Eye test:** repeat with 1-4 and 4-8 Hz, on the front set and all 64. Reported only as a warning sign.
- **Guessing baselines:** always one side (50% balanced), and "opposite of the previous trial" (75.2% on trials 2-15, near 50% on first-of-pair).
- Front and back checks also run on rest vs imagery, because the target disappears during rest.

## How we will read the result
- **Encouraging:** left/right is above chance, the movement set clearly beats front and back, and first-of-pair pre-cue is near 50%.
- **Warning:** front or back matches the movement set, or pre-cue beats chance on first-of-pair. We stop and investigate before any neural network.
- Expect roughly 55-65%. The baseline is a yardstick, not the final decoder, and a weak result is still reported.
- Electrode sets are only a rough guide to where a signal starts, because activity spreads across the scalp.

## Build order
1. Write the code and test it on **synthetic data**: it must find a planted signal, score about 50% on noise, and refuse holdout IDs.
2. Test that changing data after the target leaves pre-cue windows unchanged, and that no person appears on both sides of a fold.
3. Lock the settings and folds in `configs/` and record their hashes.
4. Run everything once, then save every prediction, the seeds and the code hash in `results/`.
5. Write the report and journal entry, then stop for your review.

## Toward the live neural network
- A small network such as EEGNet comes next, using the same people, folds, windows, causal filters and checks. It has to beat this baseline fairly.
- Its inputs already suit a headset: 8 electrodes, 2 s windows, no future data. The headset must be resampled to match.
- Calibration on a new person's data comes later and is not in this baseline.
- The 20 holdout people stay untouched until one final, frozen model is chosen.

## Please confirm
- Counting trial 15 as first-of-pair.
- The 0.5-2.5 s window, and skipping feature selection.
- That approval covers steps 1-5, including preprocessing and training this baseline on the 83 people.

## Clarifications fixed before any real score was seen (2026-12-27)
- **Secondary tests against chance** use 200 label-shuffled reruns and a normal curve fitted to them. A first version used a Wilcoxon test across people. A rehearsal on random noise showed it was overconfident, because people in one fold share a model.
- **Layout-against-layout tests** use a paired Wilcoxon test and are approximate for the same reason.
- Shuffles for the all-trials model keep the left/right pair rule.
- "4th-order" means `scipy.signal.butter(4, band)`, applied once, forward only.
- The full list of 18 secondary tests is in `configs/baseline_v1.json`.
