**Status: approved by the research lead 2026-12-29 ("Start the plan"). Development people only, one run, no purchase.**

# Plan: are four electrodes enough?

**Goal:** find out how much we lose going from eight movement electrodes to four, before buying anything. Nothing here has been run.

## The electrodes, fixed in advance
- **Main four:** C3, C4, CP3, CP4. These sit over and just behind the hand areas, farther from the eyes than the front pair.
- **Backup four:** C3, Cz, C4, Pz. BrainBit promises "any point on the 10-20 scheme", which may not include CP3 and CP4.
- **Three only:** C3, Cz, C4, to show the cost of giving one electrode up for an eye sensor.
- **Compared with:** our usual eight. No searching for a "best" four.
- **Ear reference:** BrainBit uses ear clips, so I'd copy that with one electrode by the ear. The eight are scored both as usual and this way, so only one thing changes at a time.

## Test 1, the main one: left or right, no practice
- Same decoder, 83 PhysioNet people, same groups and first-of-pair trials. Repeat on 43 OpenBMI people, never scoring a left/right order the model has seen.
- **Four are enough if,** in both datasets, they score at least 60%, and the 1.5 times wider range of the loss against eight stays within 5 points.

## Test 2: personalization (PhysioNet)
- Practise on recordings 1 and 2, score only recording 3. Report no practice, wearing it only, and labelled practice separately, for four and eight.
- Labels help only if they beat wearing it only, with the wider range above zero. With eight electrodes they didn't (+2.3 points).

## Test 3: continuous control (PhysioNet)
- Replay whole recordings through the live decoder. Report correct moves, wrong moves, and false moves per minute of rest, for four and eight.
- **Our eight already fail here:** a correct move in 8% of trials, against our 25% bar. Matching them would not mean usable control.

## Checks for every test
- Repeat with eye signals removed (a loss under 3 points passes), and check that scores before the cue stay near 50%. In OpenBMI, repeat the forearm muscle check.
- Leave out Shin2022: it lacks CP3 and CP4, and we've already used its 8 people. All holdouts stay untouched.

## What the answer means for buying
- **Main four pass:** a four-channel headset stays an option, once the open facts below are settled. **Only the backup passes:** same, using those positions.
- **Neither passes:** don't buy four channels. Ask the price of BrainBit's eight-channel Flex instead.
- A pass can't show that the BrainBit itself works. These are lab caps, so this is close to a best case. Four channels also leave no room for eye or muscle sensors.

## Ask BrainBit first
- The wet version's price (the seller page I read lists a dry set from $735), whether CP3 and CP4 fit, which ear is the reference, whether the data is unfiltered, and whether Python works on a Mac (their site lists only Windows and Linux).

## Steps
1. Write the rules down, test with planted bugs and pure noise, lock, and run once with four workers.
2. Recount separately, write the report, then **stop for review**.

## Please confirm
- The two sets of four, and the pass rule: at least 60%, losing no more than 5 points.
- "Start" approves these three tests on development people only, and no purchase.

## Details fixed by Claude before the run, not separately approved
- **Models.** PhysioNet: trained on other PhysioNet people. OpenBMI: trained on PhysioNet only, as with a new headset, so no OpenBMI order was ever seen. A second OpenBMI model (other people, other orders) is reported, not judged.
- **Loss** is always against our usual eight. The eight with an ear reference are shown too, to separate the reference from the number of electrodes.
- **Ear.** Left: T9 in PhysioNet, TP9 in OpenBMI. These are near the ear, not on it. The right side is reported as a check. Which ear BrainBit uses is unknown.
- **"Enough"** also needs the checks: eye removal costs less than 3 points, and before the cue the wider range includes or lies below 50% (PhysioNet) or made-up orders do as well (OpenBMI, p above 0.05).
- **Three outcomes, not two.** Enough; worse (the whole wider range is below zero in either dataset); otherwise **not proven**. The rule is strict: on PhysioNet, two earlier electrode sets differed so much from person to person that the average loss would have to be under about 0.6 points to pass. A miss is not the same as "four are worse".
- **Same code, own settings.** Practice strength and live thresholds are chosen for each electrode set inside its training people, by the locked procedure.
- **Three electrodes** are in test 1 only. Scrambled practice labels were tested in calibration v1 and are not repeated.
- **Reproduction.** Our usual eight must give exactly the answers reported before, in all three tests, or the run stops.
