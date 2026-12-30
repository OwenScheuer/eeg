"""Why did one pre-cue check score 54.1%? (docs/LIVE_REPLAY_PLAN.md, step 1). Development people only. Everything below was fixed before it was run.
Odd result: movement-8, pre-cue window, tuned on the last 2 labelled pairs, scored on recording 3, first-of-pair.
Rule: called chance only if (1) the best of all pre-cue checks is unremarkable, p > .05, (2) the filter does not see past the cue, and (3) it does not repeat on recording 2."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, json, multiprocessing as mp
import numpy as np
import run_calibration as rc, eeg_baseline as eb, eye_check as ec, personalize as pz
OUT = eb.ROOT / "results/precue_check"; N_PERM = 5000

def tuned(d, held, n, pull, first_only=False):
    """Same tuned model as the calibration run, with the option to tune on first-of-pair trials only (alignment unchanged)."""
    pop, m, lda = rc.population(d, np.setdiff1d(np.unique(d["who"]), held)); B = [rc.person(d, p, n, pop, m) for p in held]
    T = [{**b, "c": b["c"][::2], "cal": b["cal"][::2]} for b in B] if first_only else B; L = rc.run_logits(rc.tune(lda, T, d["y"], [pull]), np.stack([b["frozen"] for b in B])); out = np.full(len(d["y"]), -1)
    for b, l in zip(B, L): out[b["t"]] = l > 0
    return out
def shifted(d):
    """Replication: recording 1 calibrates and recording 2 is scored. Recording 3 moves to the front, where these amounts never use it for tested people."""
    i = np.concatenate([np.flatnonzero((d["who"] == p) & (d["run"] == r)) for p in dict.fromkeys(d["who"]) for r in (2, 0, 1)]); return {**{k: d[k][i] for k in d}, "run": np.tile(np.repeat([0, 1, 2], 15), len(i) // 45)}, i
pz.PIPES["motor8_eyeclean_precue"] = ("motor8", "eye", "pre")
def job(a):
    k, folds, pulls = a; held = np.array(folds[k]); d = rc.data("motor8_precue", held); r = {}
    r["as reported"] = tuned(d, held, 2, pulls["2"]); r["tuned on first-of-pair only"] = tuned(d, held, 2, pulls["2"], True); r["eye signals removed"] = tuned(rc.data("motor8_eyeclean_precue", held), held, 2, pulls["2"]); s, i = shifted(d)
    for n in (2, 4): q = np.full(len(i), -1); q[i] = tuned(s, held, n, pulls[str(n)]); r[f"recording 2, {n} pairs"] = q
    return k, r
def filter_check(p):
    """Replace everything from a cue onwards with noise: covariances before that cue must not change at all."""
    rng = np.random.default_rng(1); bad = 0
    for x, cues, _ in eb.load_person(p):
        a = eb.window_covariances(x, cues, "pre", eb.BANDS)
        for j in (2, 9): z = x.copy(); z[:, cues[j]:] = rng.normal(size=z[:, cues[j]:].shape) * 500; bad += not np.array_equal(a[:j + 1], eb.window_covariances(z, cues[:j + 1], "pre", eb.BANDS))
    return bad
def balanced(P, y, cell):  # P: (checks, trials). cell: person x hand index per trial
    n = np.bincount(cell); return np.array([np.nan_to_num(np.bincount(cell, p == y, len(n)) / n).mean() for p in P])

def main():
    OUT.mkdir(parents=True); ids = eb.SPLIT["development"]; folds = json.loads(rc.CFG.read_text())["folds"]; S = json.loads((rc.OUT / "summary.json").read_text()); ctx = mp.get_context("spawn"); res = {}
    rows = [r for r in csv.DictReader(open(rc.OUT / "predictions.csv")) if int(r["trial"]) % 2]; y = np.array([int(r["label"]) for r in rows]); who = np.unique([r["person"] for r in rows], return_inverse=True)[1]
    cols = [c for c in rows[0] if "precue" in c and not c.endswith("label:0") and not c.endswith("label_live:0")]; P = np.array([[int(r[c]) for r in rows] for c in cols]); obs = balanced(P, y, who * 2 + y); rng = np.random.default_rng(eb.SEED); top = []; one = []; target = cols.index("motor8_precue:label:2"); same = [i for i, c in enumerate(cols) if c.startswith("motor8") and "live" not in c]; top_m = []
    for _ in range(N_PERM):
        z = eb.shuffle_within(y, who, rng); b = balanced(P, z, who * 2 + z); top.append(b.max()); one.append(b[target]); top_m.append(b[same].max())
    pv = lambda v, o: float((1 + np.sum(np.array(v) >= o - 1e-12)) / (N_PERM + 1))
    res["chance"] = dict(checks=len(cols), highest=float(obs.max()), highest_is=cols[int(obs.argmax())], p_alone=pv(one, obs[target]), p_best_of_all=pv(top, obs.max()), p_best_of_movement8_frozen=pv(top_m, obs[same].max()), typical_best=float(np.median(top)), best_95th=float(np.percentile(top, 95)))
    with ctx.Pool(6) as pool: parts = pool.map(pz.one, ids, chunksize=2); res["filter"] = dict(people=len(ids[::4]), changed_windows=sum(pool.map(filter_check, ids[::4])))
    pz.D.update(ids=ids, post=np.concatenate([p[0] for p in parts]), pre=np.concatenate([p[1] for p in parts]), y=np.concatenate([p[2] for p in parts]), broad=np.stack([p[3] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids))); D = pz.D; R = {}
    with ctx.Pool(8, pz.share, (dict(D),)) as pool:
        for k, r in pool.imap_unordered(job, [(k, folds, S["pulls"][k]) for k in range(len(folds))]):
            for n, q in r.items(): R.setdefault(n, np.full(len(D["y"]), -1))[np.isin(D["who"], folds[k])] = q[np.isin(D["who"], folds[k])]
    first = (D["trial"] % 2 == 0) & (D["run"] == 2); assert np.array_equal(R["as reported"][first], P[target]), "did not reproduce the odd result"; res["variants"] = {}
    for n, q in R.items(): b = [v["balanced"] for v in pz.scores(q, (1,) if n.startswith("recording 2") else (2,)).values()]; res["variants"][n] = dict(balanced=float(np.mean(b)), ci95=ec.interval(b), people=len(b))
    i = np.flatnonzero(first & (D["trial"] > 0)); q, prev = R["as reported"], D["y"][i - 1]; acc = q[i] == D["y"][i]; sw = D["y"][i] != prev
    res["previous trial"] = dict(trials=len(i), hand_switches=float(sw.mean()), guess_opposite_to_previous=float((q[i] != prev).mean()), accuracy_when_switched=float(acc[sw].mean()), accuracy_when_repeated=float(acc[~sw].mean()), accuracy_first_trial_of_recording=float((q == D["y"])[first & (D["trial"] == 0)].mean()))
    c = res["chance"]; rep = res["variants"]["recording 2, 2 pairs"]; res["verdict"] = dict(unremarkable=c["p_best_of_all"] > .05, filter_clean=res["filter"]["changed_windows"] == 0, does_not_repeat=rep["ci95"][0] <= .5); res["verdict"]["chance"] = all(res["verdict"].values())
    json.dump(res, open(OUT / "summary.json", "w"), indent=1); print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
