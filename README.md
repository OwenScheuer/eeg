# Decoding imagined hand movements from EEG

Can a few scalp sensors tell whether someone is imagining closing their left or right fist, if the
model has never seen that person? Ten experiments on three public datasets, with checks for the
things that can fake a good score: eye movements, trial order and muscles.

The long-term goal is a helmet that shows, live, which movement a person is imagining. It is not
there yet.

- [Research brief (PDF, 2 pages)](papers/Scheuer-eeg-research-brief.pdf)
- [Technical report (PDF)](papers/Scheuer-eeg-technical-report.pdf)

![Balanced accuracy on cued trials, with 95% ranges](figures/scores.png)

**Status:** in progress. Independent high school research, not peer reviewed. Every result here is a
development result. The held-out people (20, 11 and 2) have never been downloaded, and no final test has been run.

## Results

Scores are balanced accuracy on cued trials, averaged over people the model had not seen (cross-validation by person), where guessing gets 50%. Brackets are 95% ranges over people.

| | Experiment | Result | Outcome |
|---|---|---|---|
| 1 | [Baseline](docs/BASELINE_REPORT.md) | 61.8% with 64 sensors, 61.1% with 8 | Above chance |
| 2 | [Eye check](docs/EYE_CHECK_REPORT.md) | Eye movements estimated from forehead and temple sensors score 81.7% alone; removing them causes no meaningful drop (−0.1 [−1.3, +1.1], unaligned model) | Passed |
| 3 | [Alignment and personalization](docs/PERSONALIZATION_REPORT.md) | Label-free alignment +3.6 points, to **64.8%** [61.7, 67.8] | Alignment adopted |
| 4 | [EEGNet](docs/EEGNET_REPORT.md) | +1.8 [-0.6, +4.3] over the simple model | Not passed |
| 5 | [Calibration](docs/CALIBRATION_REPORT.md) | Labelled practice +2.3 [-0.2, +4.9] over unlabelled calibration | Not passed |
| 6 | [Continuous replay](docs/LIVE_REPLAY_REPORT.md) | 8.1% correct, 2.8% wrong, no hand closed in 89% | Passed, not usable |
| 7 | [Two-stage decoder](docs/TWO_STAGE_REPORT.md) | 6.4% correct, 25% required | Not passed |
| 8 | [OpenBMI fair tests](docs/OPENBMI_FAIR_REPORT.md) | PhysioNet model scores **66.7%** [63.4, 70.0] on another lab's recordings; extra data adds 0.0 | Transfer passed |
| 9 | [Dry electrodes](docs/SHIN_REPORT.md) | 54.2% [48.9, 61.0], 8 people | Inconclusive (did not pass) |
| 10 | [Four electrodes](docs/FOUR_ELECTRODE_REPORT.md) | 63.0% and 64.0%, against 64.8% and 66.7% with eight | Not passed |

## How it works

Eight sensors over the movement area, six bands within 8-30 Hz, filters that only use past samples,
label-free alignment to each person, filter-bank common spatial patterns, and a linear classifier.
The methods are established ones. Nothing here is claimed to be new.

## Rules every experiment followed

- The plan, settings and pass rule were written before scoring, then locked by file hash in `configs/`. The scored run happened once.
- People are split, never trials. The loaders refuse held-out people.
- PhysioNet trials come in left/right pairs, so headline scores use only the first of each pair.
- In OpenBMI, 69 of 86 recordings share one trial order, so no recording is scored by a model trained on its own order.
- Every new model repeats the eye check and the before-the-cue check.
- Results that did not pass are kept and reported.

## Datasets

Not included. Get them from their owners.

| Dataset | Used here | Source |
|---|---|---|
| PhysioNet EEGMMIDB | 83 people | [doi:10.13026/C28G6P](https://doi.org/10.13026/C28G6P) |
| OpenBMI | 43 people | [doi:10.5524/100542](https://doi.org/10.5524/100542) |
| Shin 2022, dry electrodes | 8 people | [doi:10.6084/m9.figshare.20383716](https://doi.org/10.6084/m9.figshare.20383716) |

## About this copy

This is a public copy of a private working folder. Recordings, single-person predictions and working
notes are left out, so a few documents mention files that are not here. Locked documents and code are copied unedited,
because `configs/` holds their hashes.

```
configs/   splits, exclusions and locked settings
docs/      data audits, and a plan and report for each experiment
demo/      pages for the continuous replay and the recording software
papers/    research brief and technical report
scripts/   loaders, models, experiments and separate recounts
tests/     225 tests, on made-up signals
```

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests
```

224 of the 225 tests run without any recordings. The other one
(`test_nine_runs_left_out_and_the_rest_in_order_of_time`) needs the Shin 2022 recordings.

## Main limits

- The same 83 PhysioNet people were scored in nine of the ten experiments, so chance findings are more likely.
- Some people may have moved slightly. In OpenBMI, forearm muscles alone pick the correct hand 64.7% of the time. PhysioNet cannot be checked.
- Continuous results are replays of recordings, not live control. No headset has been worn. The recording software has only run on simulated signals.

## AI-assisted development

AI tools, including Claude Code (Anthropic) and ChatGPT (OpenAI), gave substantial help with this
project. Claude Code wrote most of the code, tests, plans and experiment reports under Owen Scheuer's
direction. Owen set the goal, directed the work, approved the experiment plans before they ran,
reviewed the results and takes responsibility for the content. The technical report has more detail.
