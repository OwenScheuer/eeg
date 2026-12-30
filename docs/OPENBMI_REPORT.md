# OpenBMI: overnight report

2026-12-29. **Stopped after stage 4. No OpenBMI decoding was run.**

## In short
The recordings are clean, but **69 of 86 have exactly the same left/right order**. A model tested on new people could score well by learning when in the session "right" is common, not what the brain does. Our rules, fixed beforehand, say stop, and you asked for the same.

| Stage | Outcome |
|---|---|
| 1. Documentation | Done: `OPENBMI_AUDIT.md` |
| 2. Split | 43 development, 11 holdout, locked and reproducible |
| 3. Download | 172 files, 51 GB, all checked, development people only |
| 4. Signal audit | Signals pass; **trial order fails**: `OPENBMI_QUALITY.md` |
| 5. Baseline and combining | **Not run** |

## The numbers
| | OpenBMI | PhysioNet |
|---|---|---|
| Different orders | 12 in 86 recordings | 65 and 78 in 83 people |
| Guess from trial number alone | **89.8%** | 46.4% |
| Best score from a steady drift | up to 63.5% | not measured |
| Decoding result | none | 64.8%, unchanged |

PhysioNet's result shows no sign of this problem: the model does equally well where trial number would guess right (66.1%) and wrong (66.0%).

## What I recommend
**Keep the data, change the test: never test on an order the model was trained on.** In order of value:
1. **Train on both, test on PhysioNet.** PhysioNet's orders are varied, so its test stays fair. It answers the main question: does extra data help?
2. **Train on PhysioNet, test on OpenBMI.** The model never sees OpenBMI's order.
3. **OpenBMI alone,** training and testing only on different orders. This is the weakest: 17 of 86 recordings (17 people) have another order.

For any OpenBMI score: report the common order and the others separately, shuffle whole orders rather than people, and stop if the pre-cue check beats chance. With 12 orders, OpenBMI scores will stay less certain than 43 people suggests.

**Alternative:** leave OpenBMI and find another dataset. Cleaner, but it means a new audit.

## Limits
- We showed the risk, not that a model uses it.
- The PhysioNet order check was thought of afterwards.
- Licence terms are still unconfirmed.

## Trace
Split `configs/openbmi_split.json` (seed 20261228). Checksums `configs/openbmi_sha256.txt`. Rules `OPENBMI_PLAN.md`, unchanged. Scripts `audit_openbmi.py`, `gate_openbmi.py`, `check_shared_order.py`. Outputs `results/openbmi_audit/`, `results/order_check/`. The decoding script `run_openbmi.py` is written and tested on made-up data only, and refuses to run while the audit fails. 171 tests pass. No earlier locked file changed. At most two low-priority workers; no heat warning at the checks.
