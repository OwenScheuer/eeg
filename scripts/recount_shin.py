"""Separate recount of the main Shin2022 results from saved predictions, raw file headers and saved streams. Imports none of the test code."""
import json, pathlib, re, itertools, datetime
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; Z = np.load(R / "results/shin_v1/predictions.npz"); S = json.loads((R / "results/shin_v1/summary.json").read_text()); W = np.load(R / "results/shin_v1/streams.npz"); t = {k[7:]: Z[k] for k in Z if k.startswith("trial__")}
dev = json.loads((R / "configs/shin_split.json").read_text())["development"]; out = {(e["person"], e["run"]) for e in json.loads((R / "configs/shin_exclusions.json").read_text())["excluded"]}; assert set(t["who"]) == set(dev)
# labels and run order straight from the files
FS = 250
for p in dev:
    files = [f for f in (R / "data/shin2022").glob(f"S{p[1:]}_*/*/*/*.dat") if (p, f.stem) not in out]; b = [f.read_bytes() for f in files]; when = [datetime.datetime.fromisoformat(re.search(rb"StorageTime= *(\S+)", x)[1].decode().replace("%20", "T")) for x in b]
    for r, i in enumerate(np.argsort(when)):
        n = int(re.search(rb"HeaderLen= *(\d+)", b[i][:300])[1]); s = int(re.search(rb"StatevectorLen= *(\d+)", b[i][:300])[1]); byte, bit = map(int, re.search(rb"TargetCode (\d+) (\d+) (\d+) (\d+)", b[i][:n]).groups()[2:]); a = np.frombuffer(b[i], np.uint8, offset=n); a = a[:len(a) // (64 + s) * (64 + s)].reshape(-1, 64 + s)[:, 64 + byte] >> bit & 3
        on = np.flatnonzero((a != 0) & (np.append(0, a[:-1]) == 0)); m = (t["who"] == p) & (t["run"] == r); assert list(a[on] == 1) == list(t["y"][m] == 1) and list(on) == list(t["times"][m, 0])
    assert r + 1 == len(set(t["run"][t["who"] == p]))
def score(l, m): return np.array([np.mean([((l[i] > 0) == c).mean() for c in (0, 1) for i in [m & (t["who"] == p) & (t["y"] == c)]]) for p in dev if (m & (t["who"] == p)).any()])
use = (t["times"][:, 2] - t["times"][:, 1] >= 375) & (t["trial"] % 2 == 0); flips = np.array(list(itertools.product((-1, 1), repeat=8))); p_of = lambda d: np.mean(flips @ d >= d.sum() - 1e-12); late = t["run"] >= 4; no8 = t["who"] != "D08"
def same(name, v, want): assert abs(v - want) < 1e-9, (name, v, want); print(f"{name:42}{v:.4f} matches")
T, C = S["tables"], S["changes"]; g = lambda k: Z[k.replace("|", "__")]
for k in ("nine|transfer", "unicorn|transfer", "nine|unaligned", "cursor"): v = score(g(k), use); same(k, v.mean(), T[k]["balanced"]); same(k + " p", p_of(v - .5), T[k]["p"])
for k in ("nine|pre", "nine|target"): same(k, score(g(k), t["trial"] % 2 == 0).mean(), T[k]["balanced"])
for s, n, arm in ((4, 0, "free"), (4, 4, "free"), (4, 2, "label"), (4, 4, "label"), (6, 6, "label")): k = f"nine|from{s}|{arm}{n}"; assert np.isnan(g(k)[t["run"] < s]).all(); same(k, score(g(k), use & (t["run"] >= s)).mean(), T[k]["balanced"])
d = score(g("nine|from4|label4"), use & late) - score(g("nine|from4|free4"), use & late); same("labels minus wearing", d.mean(), C["nine|from4|label4 minus nine|from4|free4"]["change"]); same("  p", p_of(d), C["nine|from4|label4 minus nine|from4|free4"]["p"])
same("eyes removed, transfer", (score(g("nine_eyeclean|transfer"), use & no8) - score(g("nine|transfer"), use & no8)).mean(), C["nine_eyeclean|transfer minus nine|transfer"]["change"])
# pretend cursor, one update at a time
o = np.zeros(len(t["y"])); sc = S["evidence_scale"]
for i in np.flatnonzero(t["trial"] % 2 == 0):
    x = 0.; e, h = (W[f"{t['who'][i]}_{t['run'][i]}_{q}"] for q in ("end", "hand"))
    for a, b in zip(e, h):
        if t["times"][i, 1] < a <= t["times"][i, 2]:
            x += b / sc * .125 / 2
            if abs(x) >= 1: o[i] = np.sign(x); break
f = t["trial"] % 2 == 0; want = 2 * t["y"] - 1
for name, val in (("correct", want), ("wrong", -want)): same(f"steering {name}", np.mean([np.mean([(o == val)[f & (t["who"] == p) & (t["y"] == c)].mean() for c in (0, 1)]) for p in dev]), S["test4"]["1.0"][name]["mean"])
