# Baseline v1: imagined left or right fist

**Run once, 2026-12-27**, on the 83 development people, with settings locked beforehand (`configs/baseline_v1.json`, SHA-256 `4e295880…41c6fd`; plan in `BASELINE_PLAN.md`). Every figure comes from `results/baseline_v1/`. Balanced accuracy, averaged over people the model never trained on. Brackets are 95% bootstrap ranges over people. The 20 holdout people were not downloaded or opened.

## Main result
All 64 electrodes, first-of-pair trials: **61.8% [59.2, 64.4]**, chance 50%. Left 60.6%, right 63.0%. None of 200 label-shuffled reruns reached it (highest 53.1%), p = 0.005, the smallest possible with 200. 65 of 83 people scored above 50%.

## Checks

| Question | Result |
|---|---|
| Eight movement electrodes | 61.1% [58.4, 63.8] |
| Unicorn layout | 59.6% [57.4, 61.9] |
| Eight forehead electrodes | **55.1% [53.1, 57.2]**, above chance |
| Eight back electrodes | 52.6% [50.9, 54.3], not above chance after correction (p = 0.054) |
| Movement minus forehead | +6.0 points, corrected p = 0.015 |
| Movement minus back | +8.5 points, corrected p < 0.001 |
| Before the cue, all 64 | 49.5% [47.9, 51.1] |
| Slow waves (1-8 Hz), all 64 / forehead | 57.3% / 54.7%, both above chance |
| Without S024 | 61.4% |

## Second-of-pair trials
A model trained on all trials scored 62.6% on first-of-pair and 66.7% on second-of-pair. Before the cue it scored 49.5% and **53.5%** (corrected p = 0.002). Brain activity before the cue therefore carries some of the answer on second-of-pair trials, as the quality audit warned. Do not quote 66.7% as decoding accuracy.

## Other tasks (all 64)
- **Rest or imagery:** 60.5% [58.6, 62.5]; rest 57.8%, imagery 63.2%. Rest has no target on screen, so this partly tests seeing a target.
- **Left, right or rest:** 45.0% [42.9, 47.0], chance 33.3%; left 42.9%, right 46.2%, rest 45.8%.

## Reading
**Plan's rule: encouraging.** The score beats chance, movement electrodes clearly beat forehead and back, and the pre-cue score sits at chance. [I]

**Not settled.** Forehead electrodes and slow waves also beat chance. Possible causes are eye movements toward the target, or movement-area signal spreading across the scalp. This run cannot separate them, so some of the 61.8% may come from the eyes. [I]

## Limits
- Development result only. The final claim needs the holdout.
- People in one fold share a model, so bootstrap ranges may be slightly narrow and layout-against-layout p-values are approximate.
- A person has 24 trials, so individual scores are noisy.
- Published 60-70% figures used other people, windows and channels; this is not a ranking.
- "Unicorn" and "movement" are subsets of a wet 64-channel cap, not recordings from a wearable.

## Descriptive picture
`scripts/activity_maps.py` measures 8-30 Hz power change per trial for the demo. On average C4 fell more for left (-1.30 dB) than right (-0.67), and C3 more for right (-1.27) than left (-0.96): the expected opposite-side pattern. It was made during the run and played no part in any model.

## Reproduce
`.venv/bin/python scripts/run_baseline.py` (about 19 minutes; it refuses to overwrite results), then `scripts/activity_maps.py` and `scripts/build_demo.py`.

## Update 2026-12-27
The eye question was tested: removing eye signals changed the movement-8 score by -0.1 points [-1.3, +1.1]. See `EYE_CHECK_REPORT.md`.
