# Shin2022 dry-electrode tests: results

**Run once, 2026-12-29. 8 development people, 79 runs. Plan: `SHIN_PLAN.md`. Stopped for review. No holdout person in any dataset was downloaded or opened.**

## The short version
- **Our PhysioNet decoder did not carry over to this dry headset:** 54.2%, not clearly above the 50% of guessing. The same decoder scores 65.3% on PhysioNet.
- **Longer practice points upward but settles nothing.** With labels: 56.6% after 2 runs and 57.8% after 4. On the later runs only, 58.9% after 6. Labels did not clearly beat just wearing the headset.
- **People differ a lot.** Two of the eight (D02, D04) do well with practice; most of the others stay near 50%.
- **The forehead sensors alone reveal the target 74% of the time,** more than any brain decoder here. Eyes are a serious problem in this task.
- **As a replayed cursor, it moves as often at rest as during steering.**

## Why nine runs were left out
Full list with file fingerprints: `configs/shin_exclusions.json`, fixed before any score.

| Runs | Reason | Harm if kept |
|---|---|---|
| `NT0` of D01, D04, D05, D06, D08, D09, D10 | Byte-for-byte the same file as that person's `BW30` | Trials counted twice, and possibly the same trial in practice and scoring |
| D01 `CV300`, D10 `BW60` | Dated 9 February 2022, weeks before that person's other runs, and most like *other* people's runs | Practice on the wrong person, possibly a holdout person |

That the last two belong to someone else is an inference, not proven. D02's `NT0` is a different recording and was kept.

## Test 1: no Shin2022 training
843 first-of-pair trials. Another 105 (11%) had under 1.5 s of steering and were left out: 64 left, 41 right.

| | Balanced score | Range | Wider range | p | Left / right |
|---|---|---|---|---|---|
| **Centre nine (headline)** | **54.2%** | 48.9 to 61.0 | 46.2 to 64.3 | .14 | 61% / 48% |
| Unicorn eight | 51.9% | 46.2 to 58.2 | 43.3 to 61.3 | .30 | 55% / 49% |
| Centre nine, no alignment | 52.1% | 49.6 to 54.2 | 48.4 to 55.3 | .07 | 54% / 51% |

| Condition agreed in advance | Met? |
|---|---|
| Wider range above 50% | **No** |
| p at most .05 | **No** |
| Removing eye signals costs under 3 points | Yes, -1.8 |
| Near 50% before the target appears | Yes, 51.5% |

**Not passed.** Leaving out runs with lost wireless data changes nothing (54.3%).

**Is it a wiring mistake?** Unlikely. The earlier Unicorn predictions on PhysioNet were reproduced exactly, a planted signal is found, and our decoder agrees with the original one: it scores 19 points [11.6, 24.6] higher when the original cursor went the right way.

**The original decoder struggled too.** Its cursor direction at the end of our window was right 55.1% of the time.

## Test 3: practice
Scored on run 5 onward, 483 trials. A run is about 4 minutes.

| Practice | Wearing it only | With labels |
|---|---|---|
| None | 52.6% [50.7, 55.0] | |
| 2 runs, about 8 min | 56.4% [51.7, 64.3] | 56.6% [51.1, 64.9] |
| 4 runs, about 17 min | 56.2% [51.7, 63.5] | **57.8% [50.5, 67.2]** |

Scored on run 7 onward, 311 trials:

| Practice | Wearing it only | With labels |
|---|---|---|
| None | 51.5% | |
| 2 runs | 55.0% | 56.7% |
| 4 runs | 54.2% | 55.0% |
| 6 runs, about 25 min | 56.7% [50.9, 65.2] | 58.9% [46.4, 71.7] |

- **Main comparison, labels minus wearing-only after 4 runs: +1.6 [-2.0, +6.0], wider -3.8 to +8.2. Not passed.** Four people improved and four got worse.
- **Four runs with labels against no practice:** +5.3 [-0.8, +12.5], p = .13. **Wearing-only against none:** +3.7 [+0.4, +8.8], p = .03, or .13 after correction. **Six runs against four, with labels:** +3.8 [-2.6, +10.0], p = .14.
- The labels carry some information: scrambled labels never reached the real score (57.8% against 51.7% on average, p = .005). That compares with wrong labels, not with wearing it only.
- **Unicorn, exploratory:** 63.0% [53.5, 73.7] with labels after 4 runs, wider 48.7 to 79.1.
- Practice was always earlier than scoring, and the same trials were scored within each table.

**Between people (looked at afterwards, not a planned test):** after 4 labelled runs D02 scored 85% and D04 69%; the other six ranged from 47% to 57%.

## Test 4: replayed steering
PhysioNet decoder, no practice, all 948 first-of-pair trials.

| Outcome | Our cursor | Original cursor |
|---|---|---|
| Correct side | 29.9% | 34.0% |
| Wrong side | 23.4% | 16.4% |
| Timed out | 16.2% | 49.6% |
| Recording ended first | 30.4% | not possible |

- Correct minus wrong: **+6.5 points [-1.0, +16.5]**, p = .10. Not clear.
- When correct, it took about 2.6 s.
- **Moves per minute: 11.9 while steering, 12.1 at rest.** It has no sense of rest. That is expected from a left/right-only decoder, and a helmet would need more.
- Half and double speed change how often it moves, not the picture: +2.1 and +7.0.

## Controls
| Control | Score | Meaning |
|---|---|---|
| Forehead alone, slow signal | **74.3% [68.2, 81.0]** | Eyes give the target away |
| Back of head alone | 47.4% | No sign of a visual shortcut |
| Before the target | 51.5% | Clean |
| Target shown, cursor not moving | 55.2% [51.6, 59.1] | A slight early signal, or the target itself |
| Our decoder when the original cursor went the wrong way | 43.7% | It largely agrees with that cursor |

- Our decoder doesn't seem to copy the eyes: it was not better when the forehead was right (-5.5 [-16.9, +5.6]).
- Only two forehead sensors exist, so eye removal is weaker than in PhysioNet.
- The forehead model was trained on other Shin2022 people, while ours was not, so 74% against 54% is not a like-for-like contest.
- Agreeing with the cursor has two possible causes we can't separate: both read the same brain signal, or the moving cursor changed the brain signal.

## What this does and doesn't show
- **Verified:** this decoder, unchanged, isn't usable on this headset and task.
- **Not shown:** that dry electrodes are the cause. The lab, people, task and feedback differ too, and we have no wet recording of the same people.
- With 8 people, moderate gains can be missed. "Not passed" is not proof of no effect.

## Checks
- Settings locked before scoring (`configs/shin_v1.json`, SHA-256 `4a045f25…55fe1`), run once in 41 s with at most four low-priority workers.
- 16 of 16 planted bugs caught. 195 tests pass. `scripts/recount_shin.py` recounts labels, order and main scores from the raw files with separate code, and matches.
- Outputs: `results/shin_v1/`.

## Recommendation
Stop testing public left/right datasets. The two most useful lessons for our own recordings: **hide or centre the cue so the eyes can't give it away, and record real rest.**
