"""After-the-run analysis of the saved two-stage outputs (docs/TWO_STAGE_REPORT.md). Not part of the agreed test; fits no model.
1. How often the detector opens in trials and in rests. 2. The best any settings could have done, chosen with hindsight on the scored people, so these are optimistic limits."""
import csv, itertools, json, multiprocessing as mp
import numpy as np
import eeg_baseline as eb, live, stages, run_live as rl, run_two_stage as ts

GRID = np.array(list(itertools.product([.125, .25, .5, 1.], [-1, -.75, -.5, -.25, 0, .1, .2, .35, .5, .75, 1, 1.5, 2, 3], [0, .1, .2, .35, .5, .75, 1, 1.5, 2, 3])))
LIMITS = [1, 2, 3, 4, 6, 8]
def person(a):
    p, per, rec = a; G = dict(half_life=GRID[:, 0], move=GRID[:, 1], hand=GRID[:, 2]); hand = np.concatenate([np.where(c[1::4] == 2, 1, -1) for _, _, c in per]); out = {}
    for name, rule, which in (("v1", live, "v1"), ("detector", live, "two_stage"), ("two_stage", stages, "two_stage")):
        first, false, minutes = [], 0, 0
        for r, (s, e, c) in enumerate(per):
            m, h = rec[which][r]; st = rule.fresh((len(GRID),)); on = np.zeros((len(m), len(GRID)), int)
            for t in range(len(m)): st, _ = rule.decide(st, float(m[t]), np.full(len(GRID), float(h[t])), G); on[t] = st["on"]
            ends = live.WIN + live.HOP * np.arange(len(m)); q = rl.score(ends, on, s, e, c); first.append(q["first"][::2]); false = false + q["false"].sum(0) + ts.carried(ends, on, s, e, c); minutes += q["rest_seconds"].sum() / 60
        f = np.concatenate(first); out[name] = [np.mean([(f[hand == h] == h * k).mean(0) for h in (-1, 1)], 0) for k in (1, -1)] + [false / minutes]
    return out
def main():
    per, Z = {}, {n: np.load(ts.OUT / f"updates_motor8_{n}.npz") for n in ("v1", "two_stage")}
    for r in csv.DictReader(open(ts.OUT / "periods.csv")): per.setdefault(r["person"], {}).setdefault(int(r["run"]), []).append((int(r["start"]), int(r["end"]), int(r["code"])))
    per = {p: [tuple(map(np.array, zip(*q[r]))) for r in eb.RUNS] for p, q in per.items()}; jobs = [(p, q, {n: [(Z[n][f"{p}_{r}_move"], Z[n][f"{p}_{r}_hand"]) for r in eb.RUNS] for n in Z}) for p, q in per.items()]; opened = []
    for p, q in per.items():
        v = [[], []]
        for r, (s, e, c) in zip(eb.RUNS, q):
            o = Z["two_stage"][f"{p}_{r}_open"]; ends = live.WIN + live.HOP * np.arange(len(o)); new = (o != 0) & (np.append(0, o[:-1]) == 0)
            for k, (a, b, code) in enumerate(zip(s, e, c)):
                if k // 2 % 2 == 0: v[int(code > 0)].append(new[(ends >= a) & (ends < b)].any())
        opened.append([np.mean(x) for x in v])
    with mp.get_context("spawn").Pool(8) as pool: R = pool.map(person, jobs, chunksize=2)
    out = dict(note="chosen with hindsight on the scored people: optimistic limits, not results", settings_tried=len(GRID), detector_opens=dict(rests=float(np.mean(opened, 0)[0]), trials=float(np.mean(opened, 0)[1])), best_correct={})
    for n in R[0]:
        c, w, f = (np.mean([r[n][i] for r in R], 0) for i in range(3)); out["best_correct"][n] = {}
        for lim in LIMITS: k = int(np.where(f <= lim, c, -1).argmax()); out["best_correct"][n][str(lim)] = dict(correct=float(c[k]), wrong=float(w[k]), false_per_minute=float(f[k]), settings=GRID[k].tolist())
    (ts.OUT / "limits.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["detector_opens"])); [print(n, {l: tuple(round(v[k], 3) for k in ("correct", "wrong", "false_per_minute")) for l, v in q.items()}) for n, q in out["best_correct"].items()]
if __name__ == "__main__": main()
