# Plan: alignment, a small MLP, then personalization

**Question:** does learning from a person's first recording improve left/right decoding in their later ones, without reading their eyes?
**Approved by the research lead 2026-12-27**, including both points at the end. Text below is as approved.
Nothing here has been run. Settings and code are locked before any score is seen.

## Setup
- 83 development people, same 10 folds. The 20 holdout people are never downloaded or opened.
- Inputs: the 8 movement sensors, 8–30 Hz, same causal filter and 0.5–2.5 s window. Unicorn layout is secondary.
- **Recording 1 (run 4) is for calibration. Recordings 2 and 3 (runs 8 and 12) are for scoring.** Every model is scored on the same 1,328 later first-of-pair trials, 16 per person.
- The baseline is rescored on those trials, so its number will differ from 61.1%.

## Models, one change at a time
1. **Baseline:** current features and LDA, no alignment.
2. **+ Alignment:** rescale each person's signal to a common reference, without labels. Before each guess it uses only that person's earlier trials, blended with the population average while there are few. Training people are aligned the same way.
3. **+ MLP:** replace LDA with one 16-unit hidden layer on the same 24 aligned features. Average of 5 random starts.
4. **+ Personalization:** fine-tune that MLP on the person's labelled recording 1, held close to the population weights, then freeze it.
- All four are run and reported, whichever wins. MLP and fine-tuning settings are chosen only inside the training people, by treating some of them as "new".

## Reported separately
- **Calibration-free (models 1–3):** no labels from the person. Models 2 and 3 do use their earlier unlabelled signal. I also report recording 1 alone, as a cold start.
- **Personalized (model 4):** uses recording 1's labels, scored only on recordings 2 and 3.

## Is the gain really personalization?
- **LDA personalized the same way:** shows whether the MLP is needed.
- **Recording 1 only, no population:** shows whether the population model helps.
- **Shuffled calibration labels:** any gain should disappear.
- **More calibration:** recordings 1 and 2, scored on 3 (secondary).

## Eye and timing controls, for every model
- Remove eye signals from calibration and scoring data, then report the paired change against the same 3-point line.
- Check whether each model does better on trials where the eyes gave the right answer.
- Repeat with the pre-cue window, which should score near 50%.

## Scoring
- Balanced accuracy, left and right separately, every person's score, and paired 95% intervals for each step.
- **One primary test:** personalized MLP minus calibration-free MLP. It counts as a gain only if the whole interval is above zero **and** it passes the eye check. The rest are secondary, with Holm correction.
- With 16 scored trials per person, small gains may stay unclear. I'll say so rather than tune until something wins.

## Steps
1. Record your approval of the three rules. Install PyTorch in the project only.
2. Write tests first, on made-up people: alignment never sees the current or later trials, scoring recordings never reach calibration, and a planted personal difference is found.
3. Rehearse on noise, lock settings, run once.
4. Report, add rows to the demo page, update the journal, then **stop for review**. No holdout and no larger networks.

## Please confirm
- **Calibration uses all 15 labelled trials of recording 1**, not just the 8 first-of-pair ones, because 8 is very few. Scoring stays first-of-pair only, and the pre-cue check would expose any leak.
- Approval covers steps 1–4, including training these models on the 83 development people.

## Details fixed before any real score was seen (2026-12-27)
Locked in `configs/personalize_v1.json`.
- **Alignment.** Each trial is rescaled by the average of that person's earlier trials, where the training population's average counts as 10 extra trials. Only complete left/right pairs before the trial count. Otherwise the reference for the second trial of a pair would contain its partner and hint at the answer.
- **MLP.** 24 aligned features, 16 hidden units, 5 random starts averaged. Weight penalty (3 values) and training length (30, 100 or 300 steps) are chosen inside the training people, with 3 inner splits.
- **Fine-tuning.** 150 steps on recording 1, with a pull toward the population weights (6 strengths). The strength is chosen the same way, separately for the MLP and LDA. Left and right count equally.
- **Setting choice** uses prediction error on the inner "new" people's recordings 2 and 3, first-of-pair trials.
- **Personalized LDA** starts from the aligned LDA and uses the same fine-tuning. **Recording 1 only** refits the baseline method on that person's 15 trials, without alignment.
- **Shuffled calibration labels:** 200 shuffles within each person's recording 1, movement-8.
- **Secondary tests:** six paired Wilcoxon tests with Holm correction, approximate because people in a fold share a model.
- **Eye check for a gain:** removing eye signals must cost the personalized MLP less than 3 points on average.
- **Checks.** 63 tests pass. Four deliberate bugs were tried. The tests caught three; the fourth (tested people included in the population average) slipped through, so a sharper test was added, which catches it. A full noise rehearsal found no gain. The first rehearsal hung because of how worker processes were started; that was fixed and does not affect the calculations.
