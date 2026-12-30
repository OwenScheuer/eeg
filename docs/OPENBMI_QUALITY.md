# OpenBMI: signal and label audit

Date: 2026-12-29. 86 offline recordings, 43 development people. Numbers: `results/openbmi_audit/summary.json` and `results/order_check/summary.json`. No left/right signal comparison was made.

## 1. Verdict
**The signals are good. The trial order is not.** The audit fails check 3, so decoding was not started.

| Check (fixed 2026-12-28) | Result |
|---|---|
| 1. Files and layout | Pass: 86/86 imagery files match published checksums, same rate and electrode order |
| 2. Labels and timing | Pass: exactly 50 left and 50 right in every recording; trials start at the cue |
| 3. Order gives nothing away | **Fail:** "opposite of the last trial" is right 56.9% (limit 55%); a guess from the last four trials 63.6% |
| 4. No duplicates | Pass |
| 5. Movement electrodes | Pass: none flagged |

## 2. The problem: nearly everyone had the same order
- **69 of 86 recordings share one identical left/right order**, and all 43 people have it at least once. There are only 12 different orders.
- Trial number alone, learned from other people, gives the right hand in **89.8%** of trials from trial 16 on. With same-order recordings left out of training it drops to 46.6%.
- Checked straight from the raw files, without our loader, in 6 recordings. The signals themselves are all different.
- The online phase is similar: 43 of 86 share one order.
- **Likely cause (inference):** the software restarted its random numbers in each session.

**Why it matters though we never give the model a trial number.** Brain signals drift over a sitting through tiredness and drying gel. In the common order, "right" becomes more frequent later on. A steady drift with no brain meaning could reach up to **63.5%** from trial 16 on, close to our 64.8% PhysioNet headline. Training and testing on the same order could reward this. This order is not unusual in that way: random orders typically allow 58.8%, and one in twenty allows 64.7% or more. The problem is that everyone shares it, so a model can learn it from other people. We have **not** shown that any model does so.

**It also weakens two planned checks.** Shuffling labels person by person breaks the shared order, so that test would be too easy to pass. Ranges over people treat 43 people as 43 separate tests of order, when most share one.

## 3. PhysioNet does not have this problem
Post hoc check on saved predictions, recordings 8 and 12, all trials (`scripts/check_shared_order.py`):
- 65 and 78 different orders among 83 people; the largest group sharing one is 3.
- Trial number guesses 46.4% [43.5, 49.3], so it does not help.
- Our aligned model scores 66.1% where that guess is right and 66.0% where it is wrong: difference +0.1 [-3.9, +4.0].

## 4. Signals
| Item | Finding |
|---|---|
| Movement electrodes | None flagged, none flat |
| Other electrodes | 10 flags in 7 recordings, mostly Fp1 and Fp2 |
| Repeated samples | Over 10% on the worst electrode in L20/2, L27/1, L50/1, L53/1 (28% in L50/1); cause unknown |
| Trials over 100 microvolts | Median 0; most is 6 of 100 (L34/1) |
| Near-identical electrode pairs | In 23 recordings; none between two movement electrodes |
| Time between cues | About 11.1 s offline and 13.1 s online. The paper implies about 13 s, so the offline rest differs |
| Pauses over 2 minutes | 22 recordings |

**Forearm muscles.** Typical change after the cue is about zero. It is clearly raised in L03 (both sessions), L17/2 and L43/1, so some people may have moved. Not compared by left and right.

**Eyes.** Deliberate sideways looks give about 172 microvolts at the eye electrodes and 17 at the movement electrodes before filtering. In 8-30 Hz that falls to 5.6 and 2.1. Eye signals still reach movement electrodes, so the eye check stays needed. Jaw clenching is worse in 8-30 Hz: 7.8 at the movement electrodes.

## 5. Not established
- Whether any model would exploit the shared order.
- Whether holdout people share it. Likely, but not checked.
- Whether others have reported it. One web search found nothing; that is not a thorough search, and we claim no discovery.
