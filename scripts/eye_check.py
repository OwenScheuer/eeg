"""Eye-movement check on baseline v1 (docs/EYE_CHECK_PLAN.md). Development people only, first-of-pair trials, baseline v1 folds.
Cleaning is a fixed linear mix of electrodes (x -> T x), so it can be applied to covariances: T C T'."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, sys, tempfile, time
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.stats import norm, wilcoxon
from sklearn.covariance import ledoit_wolf
import eeg_baseline as eb

ROOT = eb.ROOT; CFG = ROOT / "configs/eye_check_v1.json"; OUT = ROOT / "results/eye_check_v1"; N_PERM, N_BOOT, LIMIT = 200, 10_000, .03
PAIRS = {"eye": [("Af7", "Af8"), ("F7", "F8"), ("Fp1", "Fp2")], "back": [("Po7", "Po8"), ("Po3", "Po4"), ("O1", "O2")]}
six = lambda k: {c for p in PAIRS[k] for c in p}
LAY = {**eb.LAYOUTS, "no_eye58": [c for c in eb.CHANNELS if c not in six("eye")], "no_back58": [c for c in eb.CHANNELS if c not in six("back")]}
BROAD, MOVE, SLOW = (.5, 30), (8, 30), (.5, 4)   # weights for eye/back cleaning, weights for the reverse test, eye-only model
STEPS = [(i * 40, i * 40 + 40) for i in range(10)]  # 0.25 s averages, cue to 2.5 s
# name: (electrodes used, cleaning)
MODELS = {"motor8": ("motor8", None), "motor8_eyeclean": ("motor8", "eye"), "motor8_backclean": ("motor8", "back"), "unicorn": ("unicorn", None), "unicorn_eyeclean": ("unicorn", "eye"),
          "no_eye58": ("no_eye58", None), "no_eye58_eyeclean": ("no_eye58", "eye"), "no_back58": ("no_back58", None), "no_back58_backclean": ("no_back58", "back"), "front8": ("front8", None), "front8_moveclean": ("front8", "move")}
CHANGES = [["motor8_eyeclean", "motor8"], ["motor8_backclean", "motor8"], ["motor8_eyeclean", "motor8_backclean"], ["unicorn_eyeclean", "unicorn"], ["no_eye58_eyeclean", "no_eye58"], ["no_back58_backclean", "no_back58"], ["front8_moveclean", "front8"]]
PRIMARY = "motor8_eyeclean"
# Holm family, one-sided. Number: 200 shuffles with a normal curve, as in baseline v1. Name: first is lower than second, paired Wilcoxon (approximate).
SECONDARY = [["eye_only", .5], ["unicorn_eyeclean", .5], ["no_eye58_eyeclean", .5], ["front8_moveclean", .5], ["motor8_eyeclean", "motor8_backclean"], ["front8_moveclean", "front8"], ["agreement_lr_motor8", 0.], ["agreement_lr_all64", 0.]]

def causal(x, band):
    sos = butter(eb.FILTER_ORDER, band, "bandpass", fs=eb.FS, output="sos"); return sosfilt(sos, x, axis=1, zi=sosfilt_zi(sos)[:, None, :] * x[:, :1][None])[0]

def features_of(runs, step=2):
    """runs: [(signal, cues, labels)]. step=2 keeps first-of-pair trials."""
    post, eye, y, broad, move = [], [], [], 0, 0; ix = eb.CHANNELS.index
    for x, cues, lab in runs:
        cues, lab = cues[::step], lab[::step]; x = x - x.mean(0); post.append(eb.window_covariances(x, cues, "post", eb.BANDS)); y += list(lab)
        for name, band in (("b", BROAD), ("m", MOVE)):
            f = causal(x, band); C = f @ f.T / f.shape[1]
            if name == "b": broad = broad + C
            else: move = move + C
        d = causal(np.stack([x[ix(a)] - x[ix(b)] for a, b in PAIRS["eye"]]), SLOW); d = np.clip(d / np.median(np.abs(d), axis=1, keepdims=True), -6, 6)   # label-free scaling per recording; limits blinks
        eye.append(np.stack([np.concatenate([d[:, c + a:c + b].mean(1) for a, b in STEPS]) for c in cues]))
    return np.concatenate(post), np.concatenate(eye), np.array(y), broad / np.trace(broad), move / np.trace(move)

def assemble(ids, parts):
    return dict(ids=ids, post=np.concatenate([p[0] for p in parts]), eye=np.concatenate([p[1] for p in parts]), y=np.concatenate([p[2] for p in parts]), who=np.repeat(ids, [len(p[2]) for p in parts]), broad=np.stack([p[3] for p in parts]), move=np.stack([p[4] for p in parts]))

def cleaner(d, use, kind):
    """64x64 matrix that subtracts what the reference signals predict. Least squares on the people in `use`; no labels."""
    ix = eb.CHANNELS.index
    if kind == "move": R = np.zeros((8, 64)); m = [ix(c) for c in eb.LAYOUTS["motor8"]]; R[np.ix_(range(8), m)] = np.eye(8) - 1 / 8; C = d["move"][use].mean(0)
    else:
        R = np.zeros((3, 64)); C = d["broad"][use].mean(0)
        for k, (a, b) in enumerate(PAIRS[kind]): R[k, ix(a)], R[k, ix(b)] = 1, -1
    return np.eye(64) - C @ R.T @ np.linalg.pinv(R @ C @ R.T, rcond=1e-8, hermitian=True) @ R

def apply(T, C, names):
    ix = [eb.CHANNELS.index(c) for c in names]; n = len(ix); A = (np.eye(n) - 1 / n) @ T[ix]; X = A @ C @ A.T; return X / np.trace(X, axis1=-2, axis2=-1)[..., None, None]

def fold_inputs(d, folds, layout, kind):
    """One input array per fold, because cleaning weights come from that fold's training people."""
    if kind is None: return [apply(np.eye(64), d["post"], LAY[layout])] * len(folds)
    return [apply(cleaner(d, ~np.isin(d["ids"], f), kind), d["post"], LAY[layout]) for f in folds]

def cv(Xs, y, who, folds):
    out = np.full(len(y), -1)
    for X, f in zip(Xs, folds): h = np.isin(who, f); out[h] = eb.predict(eb.fit(X, y, who, 2, ~h), X[h])
    return out

def cv_lda(Z, y, who, folds):
    """Same shrinkage LDA as the baseline, on ready-made features."""
    out = np.full(len(y), -1)
    for f in folds:
        h = np.isin(who, f); w = eb.weights(y[~h], who[~h]); A, l = Z[~h], y[~h]; mu = w @ A; sd = np.sqrt(w @ (A - mu) ** 2); A = (A - mu) / sd
        m = np.stack([w[l == c] @ A[l == c] / w[l == c].sum() for c in (0, 1)]); S, _ = ledoit_wolf((A - m[l]) * np.sqrt(w * len(w))[:, None], assume_centered=True)
        coef = np.linalg.solve(S, m.T).T; out[h] = np.argmax((Z[h] - mu) / sd @ coef.T - .5 * (coef * m).sum(1), 1)
    return out

def interval(v): v = np.asarray(v); return np.percentile(v[np.random.default_rng(eb.SEED).integers(0, len(v), (N_BOOT, len(v)))].mean(1), [2.5, 97.5]).tolist()
def paired(new, old): d = np.asarray(new) - np.asarray(old); return dict(change=float(d.mean()), ci95=interval(d), people=len(d))

def agreement(main, eye, y, who):
    """Per person: main model's accuracy when the eye model was right minus when it was wrong, compared within each class, then averaged."""
    out = {}
    for p in np.unique(who):
        g = [(main[i & (eye == y)] == c).mean() - (main[i & (eye != y)] == c).mean() for c in (0, 1) for i in [(who == p) & (y == c)] if (i & (eye == y)).any() and (i & (eye != y)).any()]
        if g: out[str(p)] = float(np.mean(g))
    return out

def permute(a):
    paths, y, who, folds, seed = a; y = eb.shuffle_within(y, who, np.random.default_rng([eb.SEED, seed]))
    p = cv_lda(np.load(paths), y, who, folds) if isinstance(paths, str) else cv([np.load(q, mmap_mode="r") for q in paths], y, who, folds)
    return float(np.mean([v["balanced"] for v in eb.person_scores(y, p, who, 2).values()]))

sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def settings():
    return dict(name="eye_check_v1", primary=f"{PRIMARY} > 0.5 (200 shuffles) and change against motor8 smaller than a {LIMIT} drop", pairs=PAIRS, layouts=LAY, models=MODELS, changes=CHANGES, secondary=SECONDARY, broad=BROAD, move=MOVE, slow=SLOW, eye_steps=STEPS,
        n_perm=N_PERM, n_boot=N_BOOT, seed=eb.SEED, folds=eb.make_folds(), code_sha256={p: sha(p) for p in ("scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "configs/baseline_v1.json", "results/baseline_v1/predictions.csv")})
def one(p): return features_of(eb.load_person(p))

def main():
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    assert cfg["folds"] == json.loads((ROOT / "configs/baseline_v1.json").read_text())["folds"]; OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]
    with mp.Pool(6) as pool: d = assemble(ids, pool.map(one, ids, chunksize=2))
    y, who = d["y"], d["who"]; old = [r for r in csv.DictReader(open(ROOT / "results/baseline_v1/predictions.csv")) if int(r["trial"]) % 2]
    assert [r["person"] for r in old] == list(who) and [int(r["label"]) for r in old] == list(y); print(f"features {time.time()-t0:.0f}s", flush=True)
    S, P, null = {}, {}, {}; tested = {PRIMARY} | {a for a, b in SECONDARY if b == .5}
    with tempfile.TemporaryDirectory() as tmp, mp.Pool(8) as pool:
        def shuffles(name, paths): null[name] = pool.map(permute, [(paths, y, who, folds, s) for s in range(N_PERM)], chunksize=5)
        P["eye_only"] = cv_lda(d["eye"], y, who, folds); np.save(f"{tmp}/eye.npy", d["eye"]); shuffles("eye_only", f"{tmp}/eye.npy")
        for name, (layout, kind) in MODELS.items():
            X = fold_inputs(d, folds, layout, kind); P[name] = cv(X, y, who, folds)
            if name in tested:
                paths = [f"{tmp}/{k}.npy" for k in range(len(folds))]
                for q, x in zip(paths, X): np.save(q, x)
                shuffles(name, paths)
            print(name, f"{time.time()-t0:.0f}s", flush=True)
    for n, c in (("motor8", "lr_motor8"), ("unicorn", "lr_unicorn"), ("front8", "lr_front8")): assert list(P[n]) == [int(r[c]) for r in old], f"{n} does not reproduce baseline v1"
    per = {n: eb.person_scores(y, p, who, 2) for n, p in P.items()}; bal = {n: np.array([v["balanced"] for v in s.values()]) for n, s in per.items()}
    for n in P: S[n] = dict(balanced=float(bal[n].mean()), ci95=interval(bal[n]), recall=np.mean([v["recall"] for v in per[n].values()], 0).tolist(), people_above_half=int((bal[n] > .5).sum()))
    ag = {c: agreement(np.array([int(r[c]) for r in old]), P["eye_only"], y, who) for c in ("lr_motor8", "lr_all64")}
    obs, n0 = S[PRIMARY]["balanced"], null[PRIMARY]; ch = {f"{a} minus {b}": paired(bal[a], bal[b]) for a, b in CHANGES}; p = (1 + sum(v >= obs for v in n0)) / (N_PERM + 1); drop = -ch[f"{PRIMARY} minus motor8"]["change"]
    def pv(a, b):
        if a.startswith("agreement"): return wilcoxon(list(ag[a[10:]].values()), alternative="greater").pvalue
        if isinstance(b, str): return wilcoxon(bal[a] - bal[b], alternative="less").pvalue
        return norm.sf((bal[a].mean() - np.mean(null[a])) / np.std(null[a], ddof=1))
    raw = [float(pv(a, b)) for a, b in SECONDARY]; adj, hi = [0] * len(raw), 0
    for r, i in enumerate(np.argsort(raw)): hi = max(hi, min(1, raw[i] * (len(raw) - r))); adj[i] = hi
    out = dict(models=S, changes=ch, primary=dict(score=obs, p=p, null_max=max(n0), drop=drop, drop_ci95=[-v for v in ch[f"{PRIMARY} minus motor8"]["ci95"]][::-1], outcome="mostly eyes" if p > .05 else "mixed" if drop >= LIMIT else "mostly movement"),
        agreement={c: dict(mean=float(np.mean(list(v.values()))), ci95=interval(list(v.values())), people=len(v)) for c, v in ag.items()}, secondary=[dict(a=a, b=b, p=q, p_holm=h) for (a, b), q, h in zip(SECONDARY, raw, adj)],
        provenance=dict(config_sha256=sha("configs/eye_check_v1.json"), seconds=round(time.time() - t0)))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump(per, open(OUT / "per_person.json", "w")); json.dump(null, open(OUT / "permutation_null.json", "w"))
    with open(OUT / "predictions.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "trial", "label", *P]); w.writerows([r["person"], r["run"], r["trial"], r["label"], *(int(q[i]) for q in P.values())] for i, r in enumerate(old))
    np.save(OUT / "eye_features.npy", d["eye"].astype(np.float32)); print(f"done {time.time()-t0:.0f}s")

if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/eye_check_v1.json"))
    else: main()
