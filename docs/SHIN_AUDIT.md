# Shin2022 (NEMAR nm000315): audit

Date: 2026-12-29. Labels: **[V]** checked by me in the files, **[R]** reported by a source, **[I]** my inference. No signal was compared by left and right, and nothing was trained.
Sources: [NEMAR nm000315](https://github.com/nemarDatasets/nm000315), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9428352/), [figshare original](https://doi.org/10.6084/m9.figshare.20383716), [MOABB loader](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/shin2022.py). Numbers: `results/shin_audit/`.

## 1. Verdict
**Suitable as a small dry-electrode test, with limits.** It is useful for checking whether our PhysioNet-trained decoder works on a dry headset. It is too small to add much training data, and it can't show true live control.

| Asked about | Finding |
|---|---|
| Protocol | Cued left/right cursor steering, 10 people, one hour each |
| Electrodes | 16 dry. All 8 Unicorn positions, but only 3 of our 8 movement positions |
| Trial order | **Left/right pairs, as in PhysioNet:** the second of each pair is always the opposite |
| Visual feedback | In every trial. The first 1.9 s show only the target |
| Signal quality | Good for dry electrodes; one bad electrode in one person, some lost data in 6 recordings |
| Rest | 3 s between trials only. No long rest |

## 2. Protocol
- 3 s rest, then the target alone for about 1.9 s, then up to 6 s of steering, then about 0.9 s of result [V]. The paper says 2 s, 6 s and does not mention the result display [R].
- 24 trials per run, 12 left and 12 right [V]. One run per setting of the original decoder [R]; the electrodes and the online filter are identical in all runs [V].
- 250 Hz, g.tec g.Nautilus with dry g.SAHARA electrodes, 58-62 Hz already removed [V]. Reference and ground are not stated anywhere I looked [V].
- Licence CC BY 4.0; ethics approval and consent reported [R].

## 3. Problems found
**Copied runs.** In 7 of 8 people, `NT0` is an exact copy of `BW30` [V]. The dataset description counts both (2,640 trials), so using it as is would count trials twice. The paper says `NT0` was shared with `BW60` [R], which does not match the files.

**Two runs probably belong to someone else.** D01's `CV300` and D10's `BW60` are both dated 9 February 2022, three and eight weeks before those people's other runs [V]. For 99% of the other runs the most similar run is from the same person; for these two, the three most similar runs are all from *other* people [V]. Whose they are is unknown, possibly a holdout person's [I]. **Recommendation: leave both out.**

**Pairs.** The partner is the opposite in 100% of pairs; across pairs it is 50% [V]. Only first-of-pair trials are fair. Orders are otherwise varied: 78 different ones in 79 runs, and trial number guesses 51% [V].

**The cursor.** It follows the original decoder, which read C3 and C4 at about 10 Hz. So while steering, people watch something driven by the same brain signal we decode, and their eyes may follow it [I]. The original decoder also balanced itself using the true target of earlier trials [V], which a real headset could not do.

**Trial length depends on the original decoder.** Trials stop when the cursor hits a side. 89% of usable first-of-pair trials last at least 1.5 s and 78% at least 2.5 s [V]. Dropping short trials would favour certain trials, so the number dropped must be reported.

**No labels for electrodes.** The files name none. The online filter and the paper confirm nine: F3 F4 T7 C3 Cz C4 T8 P3 P4 [V]. The other seven (Fp1 Fp2 Fz Pz PO7 PO8 Oz) are the maker's usual order as I know it, not confirmed by a document. Tested against the signals, that order fits best of all 5,040 possible arrangements [V].

**Weak eye control.** Only Fp1 and Fp2 are near the eyes, and there are no side electrodes. Sideways looks can be removed less well than in PhysioNet.

**No muscle sensors.** Hand movement can't be ruled out. A motion sensor in the headset records head movement only [V].

## 4. Electrodes
| Set | In Shin2022 |
|---|---|
| Our 8 movement electrodes | C3, Cz, C4 only |
| Unicorn 8 (Fz C3 Cz C4 Pz PO7 Oz PO8) | All 8, five of them inferred |
| Centre nine (F3 Fz F4 C3 Cz C4 P3 Pz P4) | All 9; also in PhysioNet |

**Our main movement-8 model can't run here.** The Unicorn model can, unchanged.

## 5. Signal quality
| Item | Finding [V] |
|---|---|
| Files | 88 of 88 match published checksums |
| Usable | 79 different runs, 1,896 trials, 948 first-of-pair, 8 people |
| 8-30 Hz strength | 3.6 to 7.3 microvolts between people, similar across electrodes |
| Bad electrodes | Fp1 in D08, in all 11 of its runs (one a copy). No other flags |
| Lost wireless data | 5-32% of samples in six runs: four of D08's, one of D09's, and D01's `CV300` (already left out) |
| Original online control | Correct side in 68% of finished trials; 45% of trials timed out |

## 6. Rest
Only the 3 s between trials, about 73 s per run including the start of the run and result displays. It follows straight after steering, and a target is always on screen when steering and never when resting. So, as in PhysioNet, it can't separate *imagining* from *seeing something*. False activations per minute can be counted, but not for long rest.

## 7. What it can't answer
- **True live control.** People reacted to the original cursor, not ours. A replay can show what our decoder would have output, not how a person would have steered with it.
- **Dry against wet alone.** Lab, people, task and feedback differ too.
- **Another day.** One session per person.
- **Small effects.** With 8 people, only large changes can be shown.

## 8. Exposure
- The split (8 development, 2 holdout: D03, D07) was drawn from numbers alone before the README or paper was opened, and is locked in `configs/shin_split.json`.
- The paper's one table was removed unseen, with a filter for sentences about single people. Group-level text was read. File names of all 10 people, with recording dates, were listed.
- Only development files were requested. The figshare zip holds everyone, so it was not downloaded.
- The original online result above is a total over development people. A per-person breakdown was not looked at.
