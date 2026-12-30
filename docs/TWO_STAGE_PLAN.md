Status: approved by the research lead 2026-12-28 ("Start the plan"). The approved text is copied below unchanged. The section after it lists details Claude fixed before any new-detector result was seen.

# Plan: two-stage decoder, imagining first, then which hand

**Goal:** a much better detector for *when* someone is imagining, feeding the left/right classifier we already have.
Nothing is built yet. Development people only; the 20 holdout people are never downloaded or opened.

## Where we start
- Live v1 already asks "rest or movement?" and then "left or right?", but its first stage is weak: 8% correct, 3% wrong, 89% missed.
- **Stricter settings won't fix it.** I replayed the saved outputs with 576 settings. Even picking the best with hindsight, it reached only 13% correct at 2 false activations per minute.
- **A likely cause:** the detector divides out overall signal strength, but imagining often shows up as a drop in strength. That suits left/right and may hurt rest detection.

## What changes, one at a time
1. **Detector:** add each sensor's 8–30 Hz strength compared with that person's own recent past. No labels, cue times or future samples. Same 8 movement sensors, still an LDA.
2. **Decision:** once the detector fires, the hand stage gathers evidence from that moment, then picks left, right or "imagining, side unclear".
- The left/right classifier stays exactly as it is. Each change is compared with live v1 on the same trials.

## Success: every line must be met (first-of-pair trials)
- **Correct activations:** at least 25% of trials, and the gain over live v1 has its whole 95% range above zero.
- **Wrong hand:** at most 8% of trials.
- **Missed intentions:** no hand closes in at most 70% of trials. I'll split these into "not detected" and "side unclear".
- **False activations:** at most 2 per minute of rest.
- **Latency:** median cue-to-correct time of at most 2.5 s (now 2.65 s).
- **Confound checks:** the two conditions in the next section.
- These numbers are my proposal, not a published standard. Passing means real progress, not finished control. For **usable control** I suggest 60% correct, 10% wrong, 30% missed, 1 false per minute and 2 s.

## Eye and visual-cue checks
- **Condition 1:** with eye signals removed, and separately with back-of-head (visual) signals removed, correct activations stay at 20% or more and still beat live v1 with the same signals removed.
- **Condition 2:** the movement-sensor detector clearly beats the same detector built on 8 back-of-head sensors. If not, it may be reading the screen.
- **Timing:** report whether it fires just as the target appears or disappears, which would point to vision.
- **Long rest:** count false activations in the one-minute eyes-open recording we already have but haven't used for decoding. It has no after-effects from a previous trial.
- **What this can't settle:** in this dataset a target is always showing during imagining and never during rest. I'll also draft a recording protocol for our own headset, with "look but don't imagine" trials and imagining without a target. No recording without your approval.

## Safeguards
- Same 10 folds, with each person decoded by models that never saw them. Settings are chosen only inside the training people, then locked.
- Same tests for future samples and block size, plus planted bugs, a noise rehearsal, a pre-cue check, one real run and a separate recount.
- Live v1 files stay unchanged; this gets new files.

## Room for fingers later
- Every stage gets the same interface: signal in, answer and confidence out, or "not sure". A finger stage would run only after a hand is chosen.
- PhysioNet has no finger data, so that needs its own dataset and plan. Errors also stack: a finger can't be right if either earlier stage is wrong.

## Steps
1. Build and test the new detector alone. **Gate:** if it doesn't clearly beat the old one at telling rest from imagining, I stop and show you.
2. Add the new decision stage, rehearse, lock, run once and recount.
3. Add the new states to the live page, write the report, journal and recording protocol, then **stop for review**.

## What to expect
- **It may well fail.** 25% is about twice the best the current detector could do, and these 83 people have now been used in six experiments.
- If it fails, that suggests 8 sensors with no personal practice may not be enough, and our own recordings become the priority.

## Please confirm
- The success numbers, the confound conditions, and using the eyes-open rest recording.
- Approval covers steps 1–3, including fitting these LDA models on the 83 development people.

---

# Details fixed before step 1 ran (Claude, 2026-12-28)

**Planning look, disclosed.** The "576 settings" figure came from replaying the saved live v1 outputs of the 83 development people. No new model was fitted. The success numbers were set knowing it.

**Strength feature.** For each of the 8 sensors (after removing their shared average): log of the total 8-30 Hz power in the current 2 s window, minus its average over the person's windows from the last 30 s. Windows that overlap the current one are left out. Until 5 s of such history exists, the feature is 0.
- *Why 30 s:* it spans three to four rest/imagining cycles, so it can't follow the fixed 4 s rhythm of this dataset. A much shorter memory could.
- *Known weakness:* after a long rest, "recent past" is rest, so the feature sits near 0. The long-rest check tests this.

**Detector.** The old detector's 24 inputs plus these 8, in the same shrinkage LDA with the same training windows and weights. Without the 8, it must equal the old one exactly (tested).

**Gate (step 1).** For each person, how often an imagining period gets a higher average detector score than a rest period (50% is chance). First-of-pair trials and the rests before them. Only windows lying wholly inside a period and skipping its first 0.5 s count. The gate opens if new minus old has its whole 95% range (bootstrap over people) above zero, movement-8 sensors.

**Condition 2** uses the same measure: new detector on movement-8 minus new detector on the 8 back sensors, whole 95% range above zero.

**Condition 1**, read strictly: with each cleaning, correct activations average at least 20%, and the gain over live v1 with the same cleaning has its whole 95% range above zero.

**Success lines** are averages over people, left and right counting equally, except latency, which pools all correct first-of-pair activations as live v1 did.

**Stricter ranges, added after a noise test and before any real result.** 16 small studies on pure noise showed no bias, but the 95% ranges over people were about 1.5 times too narrow, because people in the same fold share a model. So every "whole range above zero" rule here must also hold after widening the range 1.5 times. Reports show both.

---

# Details fixed before step 2 ran (Claude, 2026-12-28)

**Step 1 result.** Gate open: +2.9 points [+1.9, +3.9], widened [+1.4, +4.4]. Condition 2 met: +11.6 [+8.7, +14.6], widened [+7.2, +16.1].

**Decision stage.** The detector opens after 4 steady updates (0.5 s) above its threshold and closes 0.25 below it. Hand evidence is averaged from the first of those updates. A hand is chosen once the average favours one side by more than the hand threshold, and stays until the detector closes. If it is open without a chosen hand, the answer is "imagining, side unclear".

**False activations, made stricter after a rehearsal and before any real step 2 result.** On made-up data the chosen hand could stay closed through rest without counting. So a hand still closed 2 s after a trial ended, when the 2 s window holds none of that trial, now also counts as one false activation. This applies to all decoders, when choosing settings and when scoring. Live v1 keeps its saved settings; its number is reported both ways.

**Settings.** Same list, goal and limit of 1.5 while choosing as live v1, chosen per fold inside the training people on movement-8 and reused with eye or back signals removed.

**Missed intentions** are split into: not detected, side unclear, and hand already closed from before the trial.

**Long rest** is played on a fresh start, as it was recorded, and again after the tasks.
