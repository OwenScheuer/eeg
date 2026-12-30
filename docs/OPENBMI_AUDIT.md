# OpenBMI (Lee2019, motor imagery): documentation audit

Date: 2026-12-28. Dataset: [GigaDB 100542](https://doi.org/10.5524/100542), paper [Lee et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/). Labels: **[V]** checked by me, **[R]** reported by a source, **[I]** my inference. Signal findings are in `OPENBMI_QUALITY.md`.

## 1. Verdict
**Usable for left against right, with one phase left out.** It cannot support finger decoding. Its rest periods have the same weakness as PhysioNet's: a cue is on screen while imagining and not while resting.

## 2. What it contains
| Item | Value | Basis |
|---|---|---|
| People | 54, two sessions on different days | [R] |
| Task | Imagine grasping with the left or right hand for 4 s | [R] |
| Trials | Per session: 100 offline without feedback, then 100 online with feedback | [R]; counts [V] in the quality audit |
| Recording | 62 electrodes, 1,000 Hz, plus 4 forearm muscle channels | [V] in files |
| Reference and ground | Nasion, AFz | [R] |
| Extra recordings | One-minute rests, and 10 s each of blinking, side-to-side and up-down eye movement, jaw clenching and arm flexing | [V] present in files |
| Size | 52 GB for our 43 people | [V] |
| Fingers | None | [R] |

## 3. Problems and what we do about them
**The online phase shows the answer's shadow.** The cross on screen moves left or right with the decoder's guess [R], so eyes can follow something related to the label [I]. We decode the offline phase only.

**The arrow gives the direction.** An arrow points left or right [R]. It is unclear whether it stays for all 4 s or only appears briefly. It may cause less sideways looking than PhysioNet's target at the edge of the screen [I], but nobody tracked eyes. Eye, front, back and pre-cue controls are repeated.

**Real movement is possible.** Hands were not restrained as far as the text says. Unlike PhysioNet, forearm muscles were recorded, so this can be tested.

**No eye channels.** We use the same three left-right electrode pairs as before (AF7/AF8, F7/F8, Fp1/Fp2). The deliberate eye movements let us measure how strongly eyes reach the movement electrodes.

**Online labels are disputed.** [MOABB's page](https://neurotechx.github.io/moabb/generated/moabb.datasets.Lee2019_MI.html) says that phase has no trial labels; a [bug report](https://github.com/NeuroTechX/moabb/issues/820) argues they are true labels. We don't need them.

**A past software bug.** An older MOABB version returned session 2 labelled as session 1 ([report](https://github.com/NeuroTechX/moabb/issues/1045)). We read the original files with our own loader.

**Session order.** Imagery came after a spelling task in the same sitting [R], so tiredness is possible.

## 4. Electrodes compared with PhysioNet
| Set | In both? |
|---|---|
| 8 movement electrodes | All 8 [V] |
| 6 eye electrodes | All 6 [V] |
| Back of head | 6 of 8: PO7 and PO8 are missing, so this is a new "back 6" [V] |
| Unicorn headset layout | Not possible, same two missing [V] |

The datasets use different reference electrodes. Averaging the 8 electrodes against each other cancels this exactly [V, tested]. Amplifiers, caps, countries and instructions still differ.

## 5. Where the files come from
- Motor imagery: the original files from the [NEMAR mirror](https://github.com/nemarDatasets/nm000338), each checked against the SHA-256 NEMAR publishes. Sizes match GigaDB for all 86 files [V].
- Artifact recordings: GigaDB directly. GigaDB publishes no checksums (its MD5 fields are empty), so these are checked against the storage server's MD5 [V].
- Our own checksums: `configs/openbmi_sha256.txt`. Licence terms were not confirmed on the dataset page and should be checked before publishing.

## 6. Exposure
- The split was drawn before the paper was opened. Claude removed the paper's tables unseen, because they list each person's accuracy. **Group averages were read:** 67-72% with each person's own training data.
- The file index lists all 54 people's file names and sizes. No holdout file was requested.
- Cross-person results from other papers were seen in search results (about 84-85% with 62 electrodes and neural networks). They use different trials, electrodes and rules, so they are not our target.

## 7. Novelty
Many studies use this dataset, including across people. We claim nothing new.
