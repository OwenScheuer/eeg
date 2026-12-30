# Our own recordings: plan and headset choice

**Status: proposal by Claude, 2026-12-29. Not approved. Nothing is bought or recorded until the research lead approves it.** Builds on `RECORDING_PROTOCOL_DRAFT.md`, which stays as history.

> **Update, 2026-12-29.** The research lead set a budget of about $500 with some flexibility and is considering the BrainBit Flex 4 Wet. **No purchase is approved.** The headset recommendation below is over that budget and is kept as history. Four channels did not pass our test (`FOUR_ELECTRODE_REPORT.md`, awaiting review). The recording software was approved and built with a simulated headset: `RECORDING_SOFTWARE.md`. People, sessions and the pass rule below are still not approved.
>
> **BrainBit Flex 4, as stated on pages read 2026-12-29.** Four channels "at any point on 10-20 scheme", though the same page's specification lists O1, O2, T3, T4. Ear clips for reference and ground. 250 Hz, 0 to 100 Hz band, Bluetooth, 12 hours. "Wet compatible when preferred" ([maker](https://brainbit.com/hardware-solutions/brainbit-flex/)). Dry set from $735 ([Bio-medical](https://bio-medical.com/brainbit-flex-4-channel-wireless-eeg-device.html)). Packets are numbered, so lost samples should show; Python is listed for Windows and Linux only ([SDK](https://sdk.brainbit.com/brainbit-2-devices/)). An eight-channel Flex exists, price not stated ([maker](https://brainbit.com/hardware-solutions/brainbit-flex8/)).
>
> **Not stated anywhere read:** price of the wet version, whether FC or CP positions fit, which ear is the reference, noise level, whether the data is unfiltered, Python on macOS.

## The question
Can we tell which fist one person is imagining, on a day the decoder has never seen, when neither eyes nor muscles can give it away?

## What earlier results taught us
| Finding | What we do about it |
|---|---|
| Forehead sensors alone scored 74% (Shin2022) and 82% (PhysioNet) | Say the cue out loud and keep the eyes on a centre dot |
| Forearm muscles alone scored 65% (OpenBMI) | Record both forearms |
| The cursor moved as often at rest as when steering | Record real rest, and "hear it but don't imagine" trials |
| Most Shin2022 people stayed near 50% after 17 minutes of practice | Practise over two days, and score on later days |
| We couldn't tell whether dry electrodes were to blame | Start with gel. Try dry later, on the same person |

## Headset
**Recommendation: OpenBCI Cyton + Daisy (16 channels) with the 19-position gel cap.**

| | OpenBCI Cyton + Daisy, gel cap | g.tec Unicorn Hybrid Black |
|---|---|---|
| Channels | 16 | 8 |
| Our sensors | Centre nine, if the cap is standard 10-20 | Unicorn eight |
| Our score on PhysioNet with those sensors | 65.3% | 61.9% |
| Eye and muscle sensors | Channels to spare | No way to add them stated |
| Electrodes | Gel | Dry or gel |
| Samples per second | 125 with all 16 channels (search summary) | 250 |
| Price seen 2026-12-29 | Bundle $3,499, **sold out**. In parts: board $1,999 to $2,499, cap from $500 (search summaries) | $1,496 |
| Set-up | Slower, messier, more to wire | Quick |

Sources: [OpenBCI bundle](https://shop.openbci.com/products/all-in-one-eeg-electrode-cap-bundle), [cap guide](https://docs.openbci.com/AddOns/Headwear/ElectrodeCap/), [board commands](https://docs.openbci.com/Cyton/CytonSDK/), [board](https://shop.openbci.com/products/cyton-daisy-biosensing-boards-16-channel) (page not opened, search summary only), [Unicorn](https://www.gtec.at/product/unicorn-hybrid-black/).

**Why not the cheaper one?** Its eight sensors leave nowhere to record eyes and muscles, and those have been the main doubt in every dataset so far.

**Before buying, confirm with OpenBCI:**
1. The cap has F3 Fz F4 C3 Cz C4 P3 Pz P4. Its guide shows positions only as a picture.
2. Some channels can measure between two stickers (eyes, forearms) while the rest share one reference. The board's commands suggest yes; they don't say so outright.
3. The sample rate with 16 channels over wireless, current price and stock.

**Try first:** ask a university EEG lab for a loan or a few hours of use. It could answer the main question without spending about $3,000.

**Channels:** centre nine, O1 and O2 (vision check), sideways eye pair, up-down eye pair, left forearm, right forearm. That is 15 of 16. At 125 samples a second the forearm channels show tension only up to about 60 Hz, so they are weaker than a real muscle recording.

## Who
**One person first, the research lead.** This tests whether the method works for them, not for people in general. Before anyone else takes part, or before planning to publish this, settle ethics approval and consent, including parental consent for anyone under 18.

## A session (about 25 minutes of trials, about an hour with set-up)
| Trial | They hear | They do | Per session |
|---|---|---|---|
| Imagine | "left" or "right" | Imagine squeezing that fist for 4 s | 80 (40 each) |
| Listen only | The same words | Nothing | 40 (20 each) |
| Rest | Nothing | Rest | 40 |

- Only a centre dot is ever on screen. No feedback in this stage.
- Order is random within a session. **No opposite pairs.** Gaps vary from 2.5 to 4.5 s.
- "Imagine" and "listen only" come in short blocks with a clear instruction.
- Short breaks, one minute of quiet rest at the start and end, and a 1 to 5 rating of how clearly they imagined after each block.
- Hands stay open and in view. Trials with movement are marked, never silently dropped.

## Days
| Day | Purpose |
|---|---|
| 0 | Check the equipment: blinks, looking left and right, eyes closed, **really** squeezing each fist, and the delay between sound and recording |
| 1, 2 | Practice sessions, used to tune the decoder |
| 3, 4 | Scored sessions, untouched until the settings are locked |

**Stop after day 0** if real squeezing or closed eyes don't show the expected changes. That means an equipment problem, and imagining is harder still.

## What counts as working
**Main test:** the PhysioNet decoder tuned on days 1 and 2, frozen, and scored on the 160 imagine trials of days 3 and 4. It passes only if all hold:
1. At least 57% correct (91 of 160), where guessing would do that well 5% of the time or less.
2. Eye channels alone and forearm channels alone don't pass that same test.
3. Removing eye and forearm signals costs less than 3 points.
4. The 2 s before the word stays near 50%, and "listen only" trials don't pass.

If the true accuracy is 60%, this passes the 57% bar about 81% of the time; at 65%, about 99%. **Passing is not the same as useful:** for control I'd want 70% or more.

**Also reported, no pass or fail:** the decoder with no practice on all four days; wearing-only against labelled practice; one practice day against two; imagining against listening and against rest; false moves per minute of rest.

## After that
- **Pass:** same person with dry electrodes, then live feedback.
- **Fail with clean signals:** real fist movements first, or more training for the person, before any new model.

## Work I can do before any headset arrives
The trial program with spoken cues, the recorder with a pretend headset, the timing check, and the analysis with planted-bug tests. All of it can be finished and locked first.

## To approve
1. The headset choice, and asking a lab before buying.
2. One person, four sessions plus an equipment day, as described.
3. The main test and its pass rule.
4. Building the software now, with a pretend headset.
