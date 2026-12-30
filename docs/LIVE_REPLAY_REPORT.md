# Live replay with aligned LDA: results

**Run once, 2026-12-28. 83 development people. Plan: `LIVE_REPLAY_PLAN.md`. Stopped for joint review. The 20 holdout people were not downloaded or opened.**

## The short version
- **It passes the test we agreed, but it isn't usable control yet.**
- On scored trials the correct hand closed first in 8.1%, the wrong hand in 2.8%, and **no hand closed in 89%**.
- **It barely tells imagining from resting.** A hand closes 1.7 times per minute of imagining and 1.3 times per minute of rest.
- When a hand does close, it is the correct one about 3 times in 4.
- The machinery works: it uses no future samples, takes well under a millisecond per update, and handles a headset-like stream with little change.

## The agreed test (movement-8, first-of-pair trials)

| Condition | Result | Met? |
|---|---|---|
| Correct minus wrong activations, whole 95% range above zero | **+5.3 points [+3.7, +7.0]** | Yes |
| Still leads with eye signals removed | +5.9 [+4.0, +7.9] | Yes |
| At most 2 false activations per minute of rest, on average | 1.30 [1.05, 1.58] | Yes |

Verified: a separate recount from the raw updates gave the same numbers.

**Why passing is not enough.** The test asked for any lead above zero, so a decoder that rarely acts can pass. We should set a harder one next, such as a minimum share of trials with a correct activation.

## Details

| Measure | Movement-8 | Eyes removed | Unicorn | Unicorn, headset-like |
|---|---|---|---|---|
| Correct hand first | 8.1% | 8.9% | 6.7% | 6.1% |
| Wrong hand first | 2.8% | 3.0% | 3.1% | 3.0% |
| Correct minus wrong | +5.3 [+3.7, +7.0] | +5.9 [+4.0, +7.9] | +3.6 [+2.0, +5.3] | +3.0 [+1.6, +4.6] |
| False activations per minute of rest | 1.30 | 1.45 | 1.08 | 1.05 |
| Activations per minute of imagining | 1.67 | 1.85 | 1.54 | 1.46 |
| Shown as uncertain | 45% | 45% | 45% | 49% |
| Cue to correct activation (median) | 2.65 s | 2.65 s | 2.80 s | 2.80 s |
| Length of an activation (median) | 1.6 s | 1.5 s | 1.5 s | 1.4 s |
| Changes of the shown answer per minute | 19 | 19 | 20 | 20 |

- **Left is weaker than right.** Left trials: 5.4% correct, 3.8% wrong. Right trials: 10.8% correct, 1.8% wrong. The Unicorn shows a smaller gap. The cause is unknown.
- **Late rather than false?** About half of the false activations (0.64 per minute) came within 2 s of a trial ending, so some may be late answers. They still count as false.
- **People differ.** 53 of 83 had a lead, 19 had none and 11 were negative. 72 were within 2 false activations per minute. Without the five best people the lead is +4.1 [+2.8, +5.4].
- **Second-of-pair trials:** +6.4 [+4.2, +8.9], reported separately because trial order can inflate them.
- **Computing time:** median 0.25 ms per update and 0.36 ms at the 99th percentile, against 125 ms between updates.

## Alignment without trial times
On the same trials, learning from all past windows scored 64.4% and the current method 64.0%: +0.4 [-1.0, +1.8]. **No loss was detected**, and a loss much larger than 1 point is unlikely. On recordings 2 and 3 it was 64.8% against 64.8%.

## Controls
- **Before the cue:** -0.1 points [-1.1, +0.9], as it should be.
- **Eyes:** removing eye signals did not reduce the lead (+0.6 [-0.5, +1.6]). The agreement check had only 16 people with enough activations, so it says little.
- **Headset-like stream** (250 samples per second, uneven blocks, 40 samples lost every 30 s): -0.4 [-1.2, +0.4] on movement-8 and -0.6 [-1.3, +0.2] on Unicorn. No clear loss.
- **Live against offline:** the block-by-block decoder and a separate offline calculation agreed to within rounding.

## What this means
- **Verified:** the live system finds some real left/right information in people it has never seen, without labels.
- **Interpretation:** the bottleneck is knowing *when* someone is imagining, not which hand. Rest against movement scored only 58.4% in baseline v1 with these sensors.
- **Unresolved:** rest has no target on screen, so even the small rest/imagining difference could partly come from what people see.

## Limits
- Replay is not a headset. Real use adds loose sensors, movement and no fixed 4-second rhythm.
- Thresholds were tuned on recordings with half rest and half imagining.
- These 83 people have now been used for six experiments.
- **Correction to one saved number:** `trial_per_minute` in `summary.json` counts only the first activation in each trial, so it can't be compared with the rest figure. The fair comparison is in `rates.json`, made by `scripts/live_rates.py` after the run. The agreed test does not use either.

## Seeing it
Double-click `Live hand control.command`, or run `.venv/bin/python scripts/live_server.py --open`. It opens on a typical person, shows mistakes as they happen, and runs on this computer only.

**For a real headset:** write one new source that yields sample blocks. The filters, decoder, decisions and page stay the same. It would still need fresh testing with that headset.

## Checks
111 tests pass, 20 of them new. They caught all ten deliberate bugs; one was missed at first, so a sharper test was added. The final noise rehearsal found nothing and the made-up signal was found. The settings list was widened after the first rehearsal, before any real live result was seen.

**Traceability:** config `configs/live_v1.json` (sha256 `bdb6246d…4fbe0`), raw output `results/live_v1/`, code hashes in the config, folds and seed as in baseline v1.

**Update 2026-12-28 (two stages).** The interpretation above, that the bottleneck is *when* and not *which hand*, was too simple. A better detector left the side unclear in 40% of trials. See `TWO_STAGE_REPORT.md`. The numbers here are unchanged.
