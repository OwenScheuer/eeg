# OpenBMI: plan and rules

**Written 2026-12-28, before any OpenBMI signal was compared by left and right.** The research lead approved the five stages, the 43:11 split and the download. Claude chose the details below overnight. They are **awaiting review**.

## Fixed at the start
- **People:** 43 development, 11 holdout (`configs/openbmi_split.json`), drawn by hash before Claude opened the paper. Holdout files are never requested.
- **Phase used:** the offline phase only (100 trials per session, no feedback). In the online phase the cross on screen moves with the decoder's guess, so what people see depends on the answer. Its trials are counted, never decoded.
- **Electrodes:** the same 8 movement electrodes as PhysioNet (FC3 FC4 C3 Cz C4 CP3 CPz CP4), averaged against each other. This cancels the difference in reference electrode exactly. The Unicorn layout cannot be tested: PO7 and PO8 are missing.
- **Processing, unchanged from our standard:** one-way 8-30 Hz filters in six bands, 0.5-2.5 s after the cue, the same CSP + LDA, the same label-free alignment from earlier trials. OpenBMI is filtered at its own 1,000 Hz, because lowering the rate first would blur time around the cue.
- **Alignment restarts each session,** since the headset was refitted.
- **Scored trials:** from trial 16 of each sitting on, in both datasets, as in our standard. PhysioNet stays first-of-pair only, for training and scoring.
- **People, never trials, are split.** Both sessions of a person stay together. 10 folds.
- **No settings are tuned.**

## The audit must pass first
Stop before decoding if any of these fails:
1. Every file matches its published checksum, and all have the same rate and electrode order.
2. Labels are consistent and balanced (45-55 of each per 100), and trials start at the cue.
3. The order gives nothing away: guessing "opposite of the last trial" scores 45-55%. If it fails like PhysioNet's, only unpredictable trials are used.
4. No recording appears twice.
5. Movement electrodes are flagged as bad in under 5% of electrode-recordings.

## Step A: our standard on OpenBMI alone
Aligned LDA, with the plain baseline beside it. **It counts as reproduced only if all hold:**
- its score is above 50%, with the range widened 1.5 times, and beats 200 label shuffles (p at most 0.05)
- removing eye signals costs less than 3 points
- movement electrodes beat the back-of-head electrodes (widened range above 0)
- before the cue it is not above chance (widened range)

**Extra controls:** eyes only, front only, back only, back signals removed, and **arm muscles only**. OpenBMI recorded both forearms, so we can check whether people really moved. If muscles alone score above chance (widened), the result is reported as "may include real movement".

**If the pre-cue check or the headline fails, stop. No combining.**

## Step B: combining the datasets
Each dataset is scored separately, always on people the model never saw.

| Training people | Question |
|---|---|
| Same dataset only | The standard |
| Other dataset only | Does it carry over to a new lab and headset? |
| Both | **Primary: does combining help?** |

- **Combining helps a dataset** only if the change (both minus same) is above 0 with the widened range and removing eye signals costs less than 3 points. Two primary tests, one per dataset.
- Every person counts equally. Alignment starts from the average of training people in the same dataset; in "other dataset only", from the other dataset, as with a brand new headset.
- On PhysioNet, "same dataset only" must reproduce our earlier aligned predictions exactly.
- All eye, back and pre-cue controls are repeated.

## Running gently
At most two low-priority workers, one job at a time. Resumable.
