"""Separate recount of results/four_v1 from its saved answers; shares no code with run_four.py. Usage: recount_four.py [folder]. Writes recount.json there."""
import json, pathlib, sys
import numpy as np
F = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1] / "results/four_v1"); Z = np.load(F / "predictions.npz"); S = json.loads((F / "summary.json").read_text()); L = np.load(F / "streams.npz"); T = json.loads((F / "periods.json").read_text()); rng = np.random.default_rng(777); worst = {}
def note(k, a, b): assert np.isfinite([a, b]).all(), k; worst[k] = max(worst.get(k, 0), abs(a - b))
def by_person(s, p, keep):
    n = {}
    for w, t, y, a in zip(Z[f"{s}__who"].tolist(), Z[f"{s}__trial"].tolist(), Z[f"{s}__y"].tolist(), p.tolist()):
        if keep(t): h = n.setdefault(w, {0: [], 1: []})[y]; h.append(a == y)
    return {w: (np.mean(v[0]) + np.mean(v[1])) / 2 for w, v in n.items() if v[0] and v[1]}
def rng95(v): v = np.asarray(v); b = rng.choice(v, (20000, len(v))).mean(1); m = v.mean(); lo, hi = np.percentile(b, [2.5, 97.5]); return [float(m), float(m + 1.5 * (lo - m)), float(m + 1.5 * (hi - m))]
counted = dict(physionet=lambda t: t >= 15 and t % 15 % 2 == 0, openbmi=lambda t: t >= 15); one, two, out = {}, {}, {}
for k in Z.files:
    if k.startswith("one__"): one[k[5:]] = by_person(k[5:].split("|")[0], Z[k], counted[k[5:].split("|")[0]]); note("test 1", np.mean(list(one[k[5:]].values())), S["test1"]["tables"][k[5:]]["balanced"])
    if k.startswith("two__"): two[k[5:]] = by_person("physionet", Z[k], lambda t: t >= 30 and t % 15 % 2 == 0); note("test 2", np.mean(list(two[k[5:]].values())), S["test2"]["tables"][k[5:]]["balanced"])
gap = lambda a, b: rng95([a[w] - b[w] for w in b])
for n in ("eight_ear", "four", "backup", "three"):
    for s, h in (("physionet", "same"), ("openbmi", "transfer")): k = f"{s}|{n}|{h}"; out[f"{k} minus eight"] = g = gap(one[k], one[f"{s}|eight|{h}"]); q = S["test1"]["changes"][f"{k} minus eight"]; note("losses", g[0], q["change"]); note("range ends (chance alone gives about 0.001)", g[1], q["wide"][0])
# steering, straight from the on/off traces: updates every 20 samples, the first at sample 320, 160 samples per second
live = {}
for n in dict.fromkeys(k.split("|")[0] for k in L.files):
    for p in T:
        good, bad, quiet, rest = {1: [], 2: []}, {1: [], 2: []}, 0, 0.
        for r in range(3):
            on = L[f"{n}|{p}|{r}"].tolist(); a, b, c = T[p][r]; starts = [(320 + 20 * i, v) for i, v in enumerate(on) if v and (i == 0 or on[i - 1] != v)]
            for j, (s, e, k) in enumerate(zip(a, b, c)):
                here = [v for t, v in starts if s <= t < e]
                if k == 0: quiet += len(here); rest += (e - s) / 160
                elif (j // 2) % 2 == 0: want = -1 if k == 1 else 1; good[k].append(bool(here) and here[0] == want); bad[k].append(bool(here) and here[0] == -want)
        m = lambda d: float(np.mean([np.mean(d[1]), np.mean(d[2])])); live.setdefault(n, {})[p] = (m(good), m(bad), quiet / rest * 60)
for n, v in live.items():
    for i, q in enumerate(("correct", "wrong", "false_per_minute")): note("test 3", np.mean([x[i] for x in v.values()]), S["test3"]["tables"][n][q]["mean"])
print({k: round(v, 6) for k, v in worst.items()}); assert all(v < (.004 if "chance" in k else 1e-9) for k, v in worst.items()), "the recount disagrees"
json.dump(dict(largest_difference=worst, losses_with_wide_range=out), open(F / "recount.json", "w"), indent=1); print("recount matches")
