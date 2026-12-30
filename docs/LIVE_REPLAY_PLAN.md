Status: approved by the research lead 2026-12-28 ("Start the plan"). The approved text is copied below unchanged. The section after it lists details Claude fixed before any real live result was seen.

# Plan: live replay with aligned LDA

**Goal:** play recordings as if a headset were sending them, decode them live, and move a virtual hand. A real headset should later replace only the first piece.
Nothing here has been built. Development people only; the 20 holdout people are never downloaded or opened.

## Step 1: the odd pre-cue result, before anything else
- One check scored 54.1% [50.5, 57.7] before the cue, with 2 labelled pairs. The saved calibration results stay as they are.
- **Chance?** Repeat all the pre-cue checks with scrambled labels, and see how often the highest one reaches 54.1%.
- **A leak?** Test a fixed list: signal left over from the previous trial, second-of-pair trials in calibration, trial order, filter timing and eye signals. A first look at trial order in recording 3 shows no pattern (50.9% switch hands).
- **Gate:** if I find a leak, or can't explain the result, I stop and show you. The live system uses no labelled practice, so it avoids that setting either way.

## The pipeline: five separate pieces
1. **Source:** sends small blocks of samples with times and sensor names, nothing else. Replay now, headset later.
2. **Signal:** one-way 8–30 Hz filters that remember their state, and a 2-second window updated 8 times a second.
3. **Decoder:** two aligned LDAs. The first asks rest or movement, the second left or right.
4. **Decision:** averages recent confidence, then says left, right, rest or **uncertain**. A hand must stay above its threshold briefly to switch on, and fall below a lower one to switch off.
5. **Display:** a local web page with a virtual hand, confidence, the live signal and the past few seconds. In replay it can show the true answer, sent separately from the decoder.

**One change to our standard:** alignment has used trial times, which a real headset won't have. Live, it learns from all past windows, rest included. I first compare it with the current method on the same trials and report any loss.

## Safeguards
- The decoder never receives labels, cue times or future samples. Tests change later samples and check that no earlier output moves, and that block size makes no difference.
- Same 10 folds: each person is decoded by a model that never saw them. Thresholds and smoothing are chosen only inside the training people, then locked.
- Eye signals removed and rescored, eye-only agreement, pre-cue check, and a rehearsal on noise.

## What I'll measure
- **False activations** per minute of rest, and how often it says "uncertain".
- **Correct and wrong hand activations** per trial, left and right separately, with first-of-pair as the headline.
- **Latency:** cue to correct activation, plus computing time per update. **Stability:** switches per minute and how long each activation lasts.
- **Primary test:** correct minus wrong activations on first-of-pair trials. It works only if the whole 95% range is above zero, it still leads with eye signals removed, and false activations average at most 2 per minute of rest.

## Ready for a real headset
- Test the same pipeline with the Unicorn's 8 sensors, a 250 Hz stream, uneven blocks and dropped samples. The headset itself would still need its own connector and fresh testing.

## Steps
1. Investigate the pre-cue result and report it. Continue only if the gate is passed.
2. Build with tests first, plant bugs, rehearse, lock settings, run once and recount.
3. Build the live page, write the report and journal, then **stop for review**.

## What to expect
- **It will be shaky.** Rest against movement scored only 58% with these 8 sensors, so expect many "uncertain" moments, missed movements and some wrong hands. The page won't hide that or show only the best people.
- During rest there is no target on screen, so rest detection may partly read what people see. Only our own recordings can settle that.
- A 2-second window means most reactions will take 1–3 seconds.

## Please confirm
- The limit of 2 false activations per minute, and alignment without trial times.
- Approval covers steps 1–3, including fitting these LDA models on the 83 development people.

---

# Details fixed before the run (2026-12-28)

These fill gaps in the approved plan. They were settled using made-up recordings only.

**Signal and alignment**
- 160 samples per second, an update every 20 samples (1/8 s), 2-second windows. Other rates are converted using past samples only.
- Alignment averages every window that ended before the current one began, plus the training population counted as ten 2-second windows. It carries over between a person's recordings. Recording 1 starts cold, with no practice.
- Filters and the hand restart at each recording, and after lost or broken samples. The first answer then comes after 2 seconds.

**Training, on training people only**
- Four windows per rest and per trial, ending 2.5, 3, 3.5 and 4 s after it starts, so none crosses into the next period.
- Left or right: first-of-pair trials only. Rest or movement: all rests and trials.

**Decision**
- Smoothing half-life from 1/8, 1/4, 1/2 or 1 s. Movement and hand thresholds each from 0, .1, .2, .35, .5, .75, 1, 1.5, 2, 3 or 4.
- For each fold, three inner splits of the training people choose the setting with the best correct-minus-wrong result among those with at most 1.5 false activations per minute. That is stricter than the limit of 2 because new people differ. If none qualifies, the quietest setting is used.
- The movement-8 settings are reused for every control and for the Unicorn sensors, so only one thing changes at a time.
- A hand switches on after 4 steady updates. It switches off when movement confidence falls .25 below its threshold, or hand confidence below half of its threshold.
- The first settings list was shorter. A rehearsal on a made-up signal showed it was too narrow, because every fold picked its strictest option. It was widened before any real live result was seen.

**Scoring**
- An activation is the moment a hand switches on. A trial's outcome is its first activation, or none. A hand already on when a trial starts does not count for that trial.
- Correct minus wrong is averaged equally over left and right for each person, over all three recordings, then over people.
- Every activation during rest counts as false, including late ones just after a trial. Those within 2 s of a trial's end are also reported separately.
- Pre-cue check: activations in the 2 s before a first-of-pair cue, scored against the coming hand. This should be about zero.
- Headset test: 250 samples per second, uneven blocks, and 40 samples lost every 30 s.

**Order of events:** tests, planted bugs, two rehearsals, full test suite, holdout check, lock (`configs/live_v1.json`), one run, separate recount.
