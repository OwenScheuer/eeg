# Our own headset recordings: draft protocol

**Newer proposal, 2026-12-29: `RECORDING_PLAN.md`.** This earlier draft is kept as history.

**Status: draft by Claude, 2026-12-28. Not approved. No recording happens until the research lead approves it.**

## The question PhysioNet can't answer
In PhysioNet a target is always on screen while someone imagines, and never while they rest. So a detector could be spotting the target rather than the imagining. These recordings separate the two.

## Five kinds of trial

| Trial | On screen | The person | What it isolates |
|---|---|---|---|
| 1. Imagine with target | Left or right target | Imagines that fist | The PhysioNet setting |
| 2. **Look only** | The same target | Looks, doesn't imagine | Seeing without imagining |
| 3. **Imagine without target** | Only the centre dot | Hears "left" or "right", imagines it | Imagining without seeing |
| 4. Listen only | Only the centre dot | Hears the same word, doesn't imagine | Hearing without imagining |
| 5. Rest | Only the centre dot | Rests | Ordinary rest |

**Main comparisons:** trial 1 against 2, and trial 3 against 4. In each pair, the person sees or hears the same thing and only the imagining differs. If the detector separates 1 from 5 but not 1 from 2, it is reading the screen.

## Timing and order
- Eyes stay on a centre dot throughout. The cue lasts the whole 4 s in trials 1 and 2, and is a short word in trials 3 and 4.
- Gaps between trials vary at random from 2.5 to 4.5 s, so rhythm can't give the answer away.
- Left and right are drawn independently, not in PhysioNet's opposite pairs. Totals are balanced within each session.
- "Imagine" and "look or listen only" come in short blocks of 8 trials with a clear instruction, in random order. The person never has to guess the rule.
- 40 trials of each kind per session: about 25 minutes of trials plus breaks. Two sessions on different days give 80 of each.
- One minute of quiet rest at the start and at the end.

**Why 80:** for one person, 40 against 40 trials leaves an uncertainty (one standard error) of about 6.5 points around chance on our detector measure. 80 against 80 brings it to about 4.6. One person can show the method works for them, not that it works for people in general.

## Checks
- **Muscles:** hands rest open and in view. Trials with a visible movement are marked, not silently dropped.
- **Eyes:** the Unicorn's usual 8 positions include no eye sensor. *Open question:* move one sensor beside the eye, or film the eyes.
- **Did they do it?** After each block, a 1 to 5 rating of how clearly they imagined.
- **Timing:** measure the delay between the screen or sound and the headset's clock before the first session.

## Analysis, to be fixed before recording
- The detector from PhysioNet is used as it is. Nothing is tuned on session 1 and then tested on session 1.
- Primary: how often trial 1 scores above trial 2, and trial 3 above trial 4, with ranges.
- Session 2 is the later recording used to judge any personal adjustment learned from session 1.

## To decide first
1. Which headset, and whether its sensors match the 8 movement positions or the Unicorn layout.
2. Who is recorded. If anyone but the research lead takes part, or the results go into a paper, check the ethics approval and consent rules that apply first, including parental consent for anyone under 18.
3. The eye-measurement question above.
