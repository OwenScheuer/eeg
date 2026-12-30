# Plan: EEGNet against aligned LDA

**Question:** does a compact neural network that learns from the signal itself beat aligned LDA on people it has never seen?
**Approved by the research lead 2026-12-27**, including both points at the end. Text below is as approved.
Nothing here has been run. Settings and code are locked before any score is seen.

## Same as last time
- 83 development people, same 10 folds, 8 movement sensors, 8–30 Hz, causal filter, 0.5–2.5 s window. The 20 holdout people are never downloaded or opened.
- Same 1,328 scored trials: first-of-pair, recordings 2 and 3. Aligned LDA (64.8%) and personalized LDA (66.5%) are rerun and must match their saved predictions exactly.

## Models
1. **Aligned LDA:** the standard to beat.
2. **EEGNet, calibration-free:** the published small design (8 time filters, 2 sensor patterns each, a few thousand weights at most), trained on first-of-pair trials from training people. Average of 5 random starts.
3. **EEGNet, fine-tuned:** the same network adjusted on all 15 labelled trials of recording 1, held close to the population weights, then frozen.
- Calibration-free and fine-tuned results are reported separately, each against the LDA version that had the same information.
- Alignment uses only the person's earlier complete pairs, as before. EEGNet gets one alignment for the whole 8–30 Hz signal, while LDA gets one per band.
- Dropout, training length and fine-tuning strength come from a short fixed list, chosen only inside the training people.

## Leakage safeguards
- All existing tests stay. New ones check that changing a tested person's later signals or labels changes no earlier prediction.
- **New risk:** EEGNet's internal normalization could learn from the trials being tested. It is frozen after population training and never updated on a tested person.

## Controls, for every model
- Remove eye signals and rescore, with paired intervals and the 3-point line. Check agreement with the eye-only model. Repeat on the pre-cue window, which should score near 50%.
- Fine-tune on scrambled calibration labels, since last time that explained part of the gain.
- EEGNet without alignment, and the Unicorn layout (both secondary).

## Decision rule
- **Primary test:** calibration-free EEGNet minus aligned LDA. It wins only if the whole 95% paired interval is above zero, it loses less than 3 points without eye signals, **and** it still leads aligned LDA on average once eye signals are removed from both.
- Fine-tuned EEGNet minus personalized LDA, and minus calibration-free EEGNet, are secondary, with Holm correction.
- If EEGNet doesn't win, aligned LDA stays the standard. I report that and don't try variants until one wins.

## Steps
1. Record alignment as the standard in the protocol.
2. Write tests first, then the network. Plant bugs on purpose, rehearse on noise and on a made-up signal it should find, and time it.
3. Lock settings, run once, recount the main result separately.
4. Report, update the demo page and journal, then **stop for review**.

## What to expect
- Only about 1,800 training trials per fold, which is little for a neural network. A tie with LDA is a realistic result.
- These 83 people have now been used several times, so a small win would still need the holdout to confirm it, later and with your approval.

## Please confirm
- The added rule that EEGNet must still lead after eye signals are removed. Last time the personalization gain mostly vanished there, yet passed.
- Approval covers steps 1–4, including training EEGNet on the 83 development people.

## Details fixed before any real score was seen (2026-12-27)
Locked in `configs/eegnet_v1.json`.
- **Network.** EEGNet-8,2 after the authors' published code, 1,618 weights. That code assumes 128 Hz, so filters and pools are stretched to cover the same time at 160 Hz (80 and 20 samples; pools of 5 and 10). The authors note that this rescaling is untested. Limits on weight size and normalization settings are as published.
- **Same calculation, faster order.** Sensors are mixed before the time filters. Tests show outputs, gradients and stored normalization match a textbook version in the published order.
- **Input.** Each trial is scaled by its own power, then aligned using only that person's earlier complete pairs.
- **Training.** Adam, rate 0.001, batches of 64, people and classes weighted equally. Dropout (0.25 or 0.5) and passes through the data (10, 30 or 90) are chosen inside the training people with 3 inner splits and 2 random starts.
- **Fine-tuning.** 60 steps with a shrinking rate and a pull toward the population weights (4 strengths, chosen the same way).
- **Controls reuse each fold's main settings,** so a control changes only the thing being tested.
- **Scrambled calibration labels:** 20 shuffles (200 last time) because each needs a full fine-tuning run. This gives a stable average but no useful p-value.
- **Secondary tests, Holm-corrected:** fine-tuned EEGNet over personalized LDA, fine-tuned over calibration-free, and aligned over unaligned EEGNet.
- **Checks.** All 78 tests pass and caught five deliberate bugs. One test exposed a rounding risk in the alignment input, fixed before locking. Cut-down rehearsals found nothing in noise and found a made-up movement signal.
