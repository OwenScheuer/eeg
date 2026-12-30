# Recording software

Approved and built 2026-12-29, with a simulated headset only. No real headset has been tried. **Simulated recordings say nothing about brains and must never be scored as data.**

**Open it:** double-click `Record session.command`. It runs on this computer only.

## What it does
| Part | File |
|---|---|
| Schedule, simulated headset, writing, reading back | `scripts/recorder.py` |
| Local server | `scripts/record_server.py` |
| Page: signal check, spoken cues, centre dot, pause, rating | `demo/record.html` |
| Spoken cues and tone (macOS voice) | `scripts/make_cues.py`, `demo/cues/` |
| Tests | `tests/test_recorder.py`, `tests/test_record_server.py` |

Sessions go to `recordings/simulated/` or `recordings/real/`, never to `data/`. Each has the raw samples, the arrival time of every block, every event, and `session.json` with the seed, schedule and file hashes. Files are written as they arrive, so a crash leaves a readable session. People are codes such as P01.

## Choices made by Claude, for review
- The session follows `RECORDING_PLAN.md`, which is **not approved**: 80 imagine, 40 listen-only, 40 rest. Change it in `schedule()`.
- Left and right are shuffled over the whole session, so a pair or a part doesn't give the next side away. Counts are equal over a session, so the last trials are slightly predictable.
- An interrupted trial is marked, not repeated or deleted.
- The signal check's words (Good, Noisy, Flat, Mains hum) use rule-of-thumb limits and look for 60 Hz mains.

## Timing
Cue times use the browser's audio clock, translated to the recorder's clock. Sample times come from the quickest block arrivals, which corrects uneven delays, a drifting headset clock and lost samples.
- In simulation with a known fixed delay, all 162 trial starts landed within 8 ms.
- **A headset's own fixed delay can't be seen from arrival times.** Until it is measured, every trial is shifted by it, and the report says so. `delay_from_pulses` measures it from sharp pulses at known times; how to make such pulses with a real headset is still open.
- The speaker's delay is taken from the browser's estimate, not measured.

## Adding a headset
Write a class with `names`, `fs`, `simulated = False` and `blocks()`, which yields numbered blocks in microvolts, and add it to `SOURCES` in `scripts/record_server.py`.
