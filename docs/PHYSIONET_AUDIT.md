# PhysioNet EEGMMIDB: documentation audit

Date: 2026-12-27. Dataset: EEG Motor Movement/Imagery Dataset v1.0.0, [doi:10.13026/C28G6P](https://physionet.org/content/eegmmidb/1.0.0/).

**Scope.** Official page, file list, published checksums, papers and other people's code READMEs. No EEG or annotation file was downloaded or opened. Labels: **[V]** checked by me, **[R]** reported by a source, **[I]** my inference.

## 1. Verdict
**Usable for the hand-movement stage, with conditions.** It cannot support finger decoding. The main threat is that the on-screen target gives the answer away through eye movements or visual attention.

## 2. What it contains
| Item | Value | Basis |
|---|---|---|
| People | 109, each with 14 runs (1,526 recordings, none missing) | [V] file list |
| Tasks | Left fist, right fist, both fists, both feet; each real and imagined | [R] official page |
| Runs | 2 one-minute rest runs, then 3 two-minute runs of each of 4 conditions | [R] |
| Trials | About 45 imagined left/right trials per person; about 4.1 s each | [R] [1][2] |
| Recording | 64 channels, 160 Hz, EDF+ | [R] |
| Size and licence | 1.9 GB zip; Open Data Commons Attribution v1.0 | [R] |
| Fingers | None | [R] |

Codes T1 and T2 change meaning by run: left/right fist in some, both fists/both feet in others.

## 3. Problems
### 3.1 The target reveals the answer (serious)
The target appears on the left or right and stays until the trial ends [R]. No eye-tracking or dedicated eye channels are listed.
- [Hasib][3] (personal repository, 105 people, unseen-person testing): a neural network scored 73.2% from 64 channels and **71.2% from six frontal channels alone** at 4-40 Hz. At 8-30 Hz the frontal result fell to 51.9%, while motor-area channels kept about 65%. [R]
- [Agrwal][2] (personal repository, 20 people): channels at the back of the head still scored 57.2% at 8-30 Hz after alignment. [R] So a frequency filter alone does not rule out visual attention. [I]
- A preregistered [study][4] of eye-movement shortcuts uses this dataset. Its results were not reviewed.

These sources are not peer reviewed and I have not reproduced them.

### 3.2 "Rest" may be easy for the wrong reason (serious for the demo)
- During rest there is no target on screen, so movement-vs-rest may partly be target-vs-no-target. [I]
- Rest also follows a movement, so it can contain after-effects. [I]
- [Wang et al.][5] took rest from the separate baseline run. Their three-class 75.07% therefore mixes class with run. [R for the method, I for the consequence]

### 3.3 Six people have irregular recordings
The [curation paper][1] drops S088, S089, S092, S100, S104 and S106 for trial counts, trial lengths or run lengths. [Two][6] [papers][7] by an overlapping group drop only S088, S089, S092 and S100, citing wrong labels (S089) and wrong timing or sampling rate (the rest). Sources disagree on S104 and S106.

### 3.4 Trial orders repeat across people
From published checksums, 1,024 of 1,308 task-run event files are byte-identical to another person's [V]. Trial number or time must never be a model input. [I]

### 3.5 Limits for the helmet goal
- One session per person, so it cannot show whether a decoder survives taking the helmet off or a new day.
- Lab cap, not a consumer helmet: real hardware will probably do worse.
- No experiment-specific paper exists according to [MOABB][8]. Age, handedness, reference electrode and screening were not found on the official page.

## 4. Published accuracy in unseen people
| Source | Task | Result | Caution |
|---|---|---|---|
| Wang et al. [5] | Left/right | 82.43% | No eye control found |
| Same | Left/right/rest | 75.07% | Rest from another run |
| Same, 8 electrodes | 2-4 classes | Up to 6.52 points lower | Headset layout, not motor-area |
| Hasib [3] | Left/right, 8-30 Hz, 16 motor channels | 62.9%; 66.7% after 10 unlabelled trials | Personal repository |
| Agrwal [2] | Left/right, 8-30 Hz | 55.2%; 64.5% after alignment | 20 people, personal repository |

**Reading.** Higher figures were obtained without a visible eye control. About 60-67% is a more realistic target for left/right in new people. [I]

## 5. Novelty
Hand decoding, a 16-electrode simulation, short unlabelled calibration and simulated real-time decoding have all been done [3]. No study was found combining about 8 motor-area electrodes, left/right/rest, eye controls and accuracy per minute of calibration. This was a brief search and is **not a novelty claim**.

## 6. Required checks before trusting any result
1. Decode from frontal channels only and from back-of-head channels only.
2. Decode from before the cue; it should be at chance.
3. Report low frequencies separately from 8-30 Hz.
4. Compare rest with a control for the target being on screen, if one can be designed.
5. Never use trial number, run number or time as an input.

## 7. Not verified
File contents against checksums, actual sampling rates, labels, signal quality, and the six irregular people. These need the next phase.

[1]: https://pmc.ncbi.nlm.nih.gov/articles/PMC10998040/
[2]: https://github.com/MansiAgrwal/eeg-motor-imagery-decoding
[3]: https://github.com/tanvir-hasib/motor-imagery-bci
[4]: https://github.com/jabarrick/physio-shortcut-audit
[5]: https://arxiv.org/abs/2004.00077
[6]: https://arxiv.org/abs/2302.08797
[7]: https://arxiv.org/abs/2212.04172
[8]: https://moabb.neurotechx.com/docs/generated/moabb.datasets.PhysionetMI.html

---

# Phase 1A addendum (2026-12-27)

Written after the research lead's outline. Still documentation, file names and file sizes only. The 83 development people had already been downloaded, but no recording has been parsed. Labels as above.

## 8. The six excluded people, checked independently
Run length can be estimated from EDF file size, given 64 channels and one-second records. The sizes come from PhysioNet's public listing; the recordings were not fetched. [V sizes, I lengths]

| Person | Evidence from file size | Reported by papers | Strength |
|---|---|---|---|
| S088, S092 | All 12 task runs about 19% smaller than normal | 128 Hz, 5.125 s tasks, 1.375 s rests | Strong |
| S100 | All 12 task runs about 20% smaller | Same | Strong |
| S089 | Run 3 is 47% larger; other sizes normal | Labels incorrect [6][7]; missing trials [1] | Moderate: the label error cannot be checked from sizes |
| S104 | Run 8 is short (about 106 s, not 123 s); others normal | Dropped by [1] only | Weak: one left/right imagery run |
| S106 | Run 5 is short (about 37 s); others normal | Dropped by [1] only | Weak: one *real-movement* run, not imagery |

At 128 Hz the S088, S092 and S100 files would last about 123 s, matching normal runs, so the sizes fit the reported sampling-rate error. The curation paper's table does not fully match these sizes for S089 and S104, and that is unresolved.

**Recommendation.** Keep all six out, as approved. The case is clear for four. For S104 and S106 it is precautionary: it costs little and was decided before any signal was seen. A paper should say so plainly.

**Development people.** All 996 task runs from the 83 have normal sizes (within about 2% of each other). [V] This does not show that their labels or signals are good.

## 9. Split
`configs/physionet_split.json`: 83 development, 20 holdout, 6 excluded, seed 20261227. Rerunning `scripts/make_physionet_split.py` reproduces it exactly. [V] All of a person's runs stay together. No holdout recording was downloaded. Six people whose individual results had been seen were barred from the holdout, so the draw was random among the other 97.

## 10. Protocol, labels and electrodes
| Runs | Task | T1 | T2 |
|---|---|---|---|
| 1, 2 | Rest: eyes open, eyes closed | - | - |
| 3, 7, 11 | Real, one fist | Left | Right |
| **4, 8, 12** | **Imagined, one fist** | **Left** | **Right** |
| 5, 9, 13 | Real | Both fists | Both feet |
| 6, 10, 14 | Imagined | Both fists | Both feet |

Sources: official page and [MNE documentation][9]. [R] T0 is rest in every task run.
- **Order is fixed:** real one-fist runs always come before imagined ones. Practice, fatigue and time are therefore mixed with real versus imagined. [I]
- **Preprocessing:** the official page lists none. One paper says no hardware filters were used [6]. The reference electrode is not stated.
- **Electrodes:** all 64 names were checked against the calibration file and the official map. [V] Not recorded: Nz, F9, F10, FT9, FT10, A1, A2, TP9, TP10, P9, P10. Positions are nominal; individual measurements were not found.

## 11. Confounds
**Visual target and eyes.** See 3.1. In addition, [Dose et al.][10] say one filter of their own network probably responds to eye signals. [R] This is the paper whose accuracy later work compares against.

**Muscle activity.** The official page describes no muscle (EMG) recording and no check that people kept still during imagery, so small real movements cannot be ruled out. [I] In [a study that did record EMG][11], some imagery trials showed muscle activation, though brain-rhythm changes on the opposite side did not depend on it in the quasi-movement condition. [R] Forehead, jaw and neck muscle can also reach edge electrodes. [I]

**Rest versus imagery.** See 3.2. Both main three-class benchmarks [5][10] took rest from the **eyes-open baseline run**, while imagery came from other runs. A model could learn "which run" or "is a target showing". [R method, I consequence] Published three-class scores should not be used as targets.

## 12. Benchmarks in unseen people
| Study | People | Task | Testing | Result |
|---|---|---|---|---|
| [Dose 2018][10], journal figures | 105 | L/R; plus rest; plus feet | 5-fold by person | 80.38 / 69.82 / 58.58% |
| [Wang 2020][5] | 105 | Same | 5-fold by person | 82.43 / 75.07 / 65.07% |
| [CCST 2026][12] | 109 | L/R, 7-30 Hz | Leave one person out | 71.89%; rivals about 49-55% |
| [GAF-PLV 2026][13] | 105 | L/R, 8-30 Hz | Leave one person out | 58.07% (SD 8.27) |
| Same, best of 8 models | 30 | L/R, 0.4 s windows | Nested leave one person out | 65.09% |
| Same | 30 | 4 classes (chance 25%) | Nested leave one person out | 37.82% |
| Hasib [3], not peer reviewed | 105 | L/R, 8-30 Hz, 16 channels | 5-fold by person | 62.9%; 66.7% re-centred |

Results differ in people, windows, channels and tuning, so this is not a ranking. CCST kept all 109 people, including the irregular ones. **Pattern:** the two results near 80% did not report an eye control in the text read; analyses limited to 7-30 Hz mostly land at 58-72%. A credible left/right target is **60-70%**. No trustworthy left/right/rest benchmark was found. [I]

## 13. Headset compatibility
| Layout | In this dataset? | Fit for the goal |
|---|---|---|
| [Unicorn Hybrid Black][14]: Fz C3 Cz C4 Pz PO7 Oz PO8 | All 8 | Good first simulation: three motor sites, 250 Hz |
| [OpenBCI Mark IV][15], 8-channel default: Fp1 Fp2 C3 C4 P7 P8 O1 O2 | All 8 | Only C3 and C4 are motor sites; Fp1 and Fp2 are the most eye-prone |
| Custom motor set: FC3 FC4 C3 Cz C4 CP3 CPz CP4 | All 8 | Likely best for the task; needs movable electrodes |
| Ear and forehead bands (TP9, AF7, AF8, TP10) | TP9 and TP10 missing | Unsuitable: no motor sites |

Only electrode *position* can be simulated here. Dry electrodes, headset noise, a different reference, movement and re-wearing cannot. Results will be an optimistic limit. [I] Data must be resampled to a common rate.

## 14. Recommendations for approval
1. Keep the split and six exclusions as locked.
2. Take rest from **within the imagery runs**, never from the baseline runs.
3. Report left/right and rest/imagery separately as well as the three-class score, so easy rest cannot hide weak left/right.
4. Use 8-30 Hz for the main analysis; treat lower frequencies as an eye-movement test.
5. Require front-only, back-only and before-cue control tests.
6. Compare 64 channels, the Unicorn layout and the custom motor set.

## 15. Still uncertain
Reference electrode; whether anyone moved or looked at the target; S089's exact fault; age and handedness; whether rest can be separated from "no target on screen". Several papers were read in part, and the CCST, Hasib and Agrwal code was not checked.

[9]: https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html
[10]: https://new.eurasip.org/Proceedings/Eusipco/Eusipco2018/papers/1570435270.pdf
[11]: https://pmc.ncbi.nlm.nih.gov/articles/PMC9964598/
[12]: https://pmc.ncbi.nlm.nih.gov/articles/PMC12820037/
[13]: https://pmc.ncbi.nlm.nih.gov/articles/PMC13511235/
[14]: https://in.mathworks.com/products/connections/product_detail/unicorn-bi.html
[15]: https://shop.openbci.com/products/ultracortex-mark-iv

**Correction, 2026-12-27.** Section 6 says pre-cue decoding should be at chance. Trials come in left/right pairs, so it can exceed chance on second-of-pair trials through carry-over. See `PHYSIONET_QUALITY.md`.
