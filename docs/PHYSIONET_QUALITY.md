# PhysioNet EEGMMIDB: development data-quality audit

Date: 2026-12-27. **83 development people, 1,162 recordings.** No holdout or excluded person was opened. No filtering, cleaning, exclusion or training. Signal measures ignored left/right labels; labels were used only for counting and timing.

**Reproduce:** `scripts/audit_physionet_quality.py`, then `scripts/summarise_physionet_quality.py` (environment: `requirements.txt`). Output: `results/quality_audit/`. The EDF reader matched MNE on 25 randomly chosen files, for signals and annotations.

## 1. Verdict
The recordings are consistent and usable, and I recommend no further exclusions. **The trial order is partly predictable**, which changes how controls and splits must work.

## 2. Unexpected finding: trials come in left/right pairs
- In **all 996 task runs**, trials 2, 4, 6, ... 14 are the opposite of the trial before.
- Trials 3, 5, ... 15 differ from the one before 50.5% of the time, as chance would give.
- Guessing "opposite of the previous trial" is **75.2% correct** on trials 2-15 with no brain data. That beats most published left/right results.

The same holds for hands/feet and for real movement. The dataset page does not mention it in the text read. Whether others have reported it was not searched.

**Why it matters (interpretation)**
1. Brain activity from one trial can linger into the next. A decoder that sees it can infer the next answer.
2. **The pre-cue control can score above chance without a coding error**, but only on even trials. This corrects `PHYSIONET_AUDIT.md` section 6, which said it should be at chance.
3. Subtracting each trial's pre-cue baseline can carry the previous trial's label into the current one.
4. Splitting a pair between training and validation reveals the validation label's opposite.

## 3. Structure
| Check | Result |
|---|---|
| Sampling rate, channels, order, units | 160 Hz, 64, identical in every file |
| Files complete | 1,162 of 1,162 |
| Task runs | All 996: 15 rests alternating with 15 trials, starting with rest and ending with a trial |
| Trial length | 4.0-4.1 s; rests 4.1-4.3 s |
| Annotations against `.event` files | Match in all 996 task runs. The 166 rest-run event files contain no events; the EDF annotation is present |
| Imagined left/right per person | 21-24 left, 21-24 right (1,881 and 1,854 in total) |
| Rest per person in those runs | 45, about twice either fist |
| Duplicate recordings, clipping | None |
| Recording dates | All identical, so the real date is unavailable |

**Zero padding.** 397 runs end with up to 0.9 s of constant values, always after the last labelled trial. Trim before filtering.

## 4. Signal quality
A channel is flagged if its 8-30 Hz amplitude is over 3 times, or under a third of, that recording's median channel. This rule is mine and descriptive.

- **Flagged:** 600 of 74,368 channel-recordings (0.8%). Half are T10, which is usually *low*. The cause is unknown.
- **Movement-area electrodes** (FC3, FC4, C3, Cz, C4, CP3, CPz, CP4): only FC4 in S024, in 2 of 249 imagined-fist runs. The other Unicorn electrodes: none.
- **S024** is the weakest recording: nine front electrodes are persistently noisy.
- **60 Hz mains noise** exceeds 8-30 Hz activity in 10 people: S005, S007, S009, S017, S024, S028, S032, S060, S063, S066. An 8-30 Hz filter should remove most of it.
- **Amplitude** varies widely between people (typical 8-30 Hz level 2.6 to 43.7 microvolts), so per-person scaling needs a leakage-safe design.
- **Near-identical electrodes** (correlation above 0.999, unfiltered) occur in 260 runs. Possible causes are gel bridging or shared drift. Both electrodes are in the headset sets for S029, S062, S064, S076 and S081. S091 has the most overall.
- **Muscle:** S009, S067, S058, S024 and S017 have the most 30-58 Hz activity. This may be muscle and cannot be confirmed.

**Discarded first attempt.** An earlier rule (more than 200 microvolts within one second) flagged 42% of channel-recordings because it reacted to slow drift in unfiltered data. It was replaced; `rail_fraction` in `runs.csv` still holds it.

## 5. Recommendations for approval
1. **Exclude nobody else.** Rerun the final analysis without S024 as a sensitivity check.
2. **Group by pair, not only by trial.** Trials 1-2, 3-4, ... 13-14, and 15 alone, each with their rests, stay together. This tightens the approved trial-group rule.
3. **Pair each trial with the rest before it.** Every trial has one; the last trial of each run has no rest after it.
4. **Report pre-cue and main results separately for first-of-pair and second-of-pair trials.** Signals that only work on second-of-pair trials point to carry-over.
5. **No per-trial pre-cue baseline subtraction**, and no previous-trial, trial-number or run-time inputs.
6. **Add "opposite of the previous trial" as a no-brain comparison.**
7. Trim zero padding before filtering. For the pre-cue control, cut first, then filter.

## 6. Not established
Whether carry-over really exists in the signal; whether labels match what people did; eye or muscle activity by class; S089's fault. The first needs an approved analysis.
