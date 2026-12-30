"""Aligned LDA on OpenBMI, then OpenBMI combined with PhysioNet (docs/OPENBMI_PLAN.md). Development people only.
Usage: run_openbmi.py features | --lock | A | B      Two low-priority workers at most."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, sys, time
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import eeg_baseline as eb, eye_check as ec, personalize as pz, openbmi as ob

ROOT = eb.ROOT; CFG, OUT = ROOT / "configs/openbmi_v1.json", ROOT / "results/openbmi_v1"; FEATURES = OUT / "features"
WIDEN, WARMUP, N_SHUFFLE, WORKERS = 1.5, 15, 200, 2
LAY = dict(move="FC3 FC4 C3 Cz C4 CP3 CPz CP4".split(), front="Fp1 Fp2 AF7 AF3 AF4 AF8".split(), back="PO3 POz PO4 O1 Oz O2".split())   # electrodes both datasets have
COMMON = LAY["move"] + "Fp1 Fp2 AF7 AF8 F7 F8 AF3 AF4".split() + LAY["back"]
PAIRS = dict(eye=[("AF7", "AF8"), ("F7", "F8"), ("Fp1", "Fp2")], back=[("PO3", "PO4"), ("O1", "O2")])
PIPES = dict(move=("move", None, "post"), move_eyeclean=("move", "eye", "post"), move_backclean=("move", "back", "post"), move_precue=("move", None, "pre"), front=("front", None, "post"), back=("back", None, "post"))
MUSCLE_BANDS = [(20, 55), (65, 115)]                          # forearm muscles, clear of 60 and 120 Hz mains
SETS = ("openbmi", "physionet"); other = lambda s: SETS[1 - SETS.index(s)]

# ---------- features ----------
def causal(x, band, fs):
    sos = butter(eb.FILTER_ORDER, band, "bandpass", fs=fs, output="sos"); return sosfilt(sos, x, axis=1, zi=sosfilt_zi(sos)[:, None, :] * x[:, :1][None])[0]
def covariances(x, cues, fs, seconds):
    """Same filters and window as eeg_baseline.window_covariances, at any sampling rate."""
    a, b = (round(s * fs) for s in seconds); out = np.empty((len(cues), len(eb.BANDS), len(x), len(x)))
    for k, band in enumerate(eb.BANDS):
        y = causal(x, band, fs)
        for i, c in enumerate(cues): assert c + a >= 0 and c + b <= x.shape[1]; s = y[:, c + a:c + b]; out[i, k] = s @ s.T / s.shape[1]
    return out
def recording(x, cues, fs, emg=None):
    """x: COMMON electrodes. Returns post, pre, slow eye features, broad covariance, muscle features."""
    x = x - x.mean(0); f = causal(x, ec.BROAD, fs); broad = f @ f.T / f.shape[1]; ix = COMMON.index
    d = causal(np.stack([x[ix(a)] - x[ix(b)] for a, b in PAIRS["eye"]]), ec.SLOW, fs); d = np.clip(d / np.median(np.abs(d), axis=1, keepdims=True), -6, 6); q = fs // 4
    eye = np.stack([np.concatenate([d[:, c + i * q:c + (i + 1) * q].mean(1) for i in range(10)]) for c in cues]); mus = np.zeros((len(cues), 0))
    if emg is not None:
        e = [causal(emg, b, fs) for b in MUSCLE_BANDS]; mus = np.array([[np.log(v[k, c + fs // 2:c + 5 * fs // 2].var() + 1e-12) for v in e for k in range(len(v))] for c in cues]); mus = (mus - mus.mean(0)) / mus.std(0)
    return covariances(x, cues, fs, (.5, 2.5)), covariances(x, cues, fs, (-2, 0)), eye, broad / np.trace(broad), mus
def person_openbmi(p):
    out = []
    for s in ob.SESSIONS: r = ob.load(p, s, "train"); assert r["fs"] == ob.FS and r["names"] == ob.CHANNELS; out.append((*recording(r["x"][[r["names"].index(c) for c in COMMON]], r["cues"], ob.FS, r["emg"]), r["y"]))
    n = [len(o[5]) for o in out]
    return dict(post=np.concatenate([o[0] for o in out]), pre=np.concatenate([o[1] for o in out]), eye=np.concatenate([o[2] for o in out]), broad=np.mean([o[3] for o in out], 0), muscle=np.concatenate([o[4] for o in out]), y=np.concatenate([o[5] for o in out]), sitting=np.repeat([0, 1], n), trial=np.concatenate([np.arange(k) for k in n]))
def person_physionet(p):
    """The locked PhysioNet code computes these, so our earlier results can be reproduced exactly."""
    runs = eb.load_person(p); ix = [[c.upper() for c in eb.CHANNELS].index(c.upper()) for c in COMMON]; g = np.ix_(ix, ix); post, pre, y, broad = [], [], [], 0
    for x, cues, lab in runs:
        x = x - x.mean(0); f = ec.causal(x, ec.BROAD); broad = broad + f @ f.T / f.shape[1]; y += lab
        for w, o in (("post", post), ("pre", pre)): o.append(eb.window_covariances(x, cues, w, eb.BANDS)[..., g[0], g[1]])
    return dict(post=np.concatenate(post), pre=np.concatenate(pre), eye=ec.features_of(runs, step=1)[1], broad=(broad / np.trace(broad))[g], muscle=np.zeros((45, 0)), y=np.array(y), sitting=np.zeros(45, int), trial=np.arange(45))
def make(a):
    s, p = a; f = FEATURES / s / f"{p}.npz"
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f"part_{p}.npz"); np.savez(t, **dict(openbmi=person_openbmi, physionet=person_physionet)[s](p)); t.rename(f)
def folds_of(s):
    if s == "physionet": return eb.make_folds()
    r = sorted(ob.SPLIT["development"], key=lambda p: hashlib.sha256(f"openbmi_v1:{eb.SEED}:{p}".encode()).hexdigest()); return [sorted(r[i::eb.N_FOLDS]) for i in range(eb.N_FOLDS)]
def describe(d, s):
    """Which trials may train and score, and how many earlier trials each may align with."""
    paired = s == "physionet"; first = d["trial"] % 2 == 0 if not paired else (d["trial"] % 15) % 2 == 0
    d["use"] = first if paired else np.ones(len(d["y"]), bool); d["score"] = d["use"] & (d["trial"] >= WARMUP); d["past"] = d["trial"] - ((d["trial"] % 15) % 2 if paired else 0); return d
def gather(s, parts, ids):
    d = {k: np.concatenate([q[k] for q in parts]) for k in ("post", "pre", "eye", "muscle", "y", "sitting", "trial")}; d["broad"] = np.stack([q["broad"] for q in parts]); d["ids"] = np.array(ids); d["who"] = np.repeat(ids, [len(q["y"]) for q in parts]); return describe(d, s)
def load(s):
    ids = {"openbmi": ob, "physionet": eb}[s].SPLIT["development"]; return gather(s, [dict(np.load(FEATURES / s / f"{p}.npz")) for p in ids], ids)

# ---------- one model ----------
def cleaner(d, train, kind):
    n = len(COMMON); ix = COMMON.index
    if kind is None: return np.eye(n)
    R = np.zeros((len(PAIRS[kind]), n)); C = d["broad"][np.isin(d["ids"], train)].mean(0)
    for k, (a, b) in enumerate(PAIRS[kind]): R[k, ix(a)], R[k, ix(b)] = 1, -1
    return np.eye(n) - C @ R.T @ np.linalg.pinv(R @ C @ R.T, rcond=1e-8, hermitian=True) @ R
def inputs(d, pipe, M):
    layout, _, window = PIPES[pipe]; names = LAY[layout]; n = len(names); A = (np.eye(n) - 1 / n) @ M[[COMMON.index(c) for c in names]]; X = A @ d[window] @ A.T; return X / np.trace(X, axis1=-2, axis2=-1)[..., None, None]
def align(X, d, pop):
    """Whiten each trial by its sitting's earlier trials, with the population average counting as 10 trials. No labels, nothing from the trial itself or later."""
    R = np.empty_like(X); key = np.char.add(d["who"].astype(str), np.char.add("|", d["sitting"].astype(str)))
    for k in np.unique(key):
        i = np.flatnonzero(key == k); assert (d["trial"][i] == np.arange(len(i))).all(); total = np.concatenate([np.zeros((1, *X.shape[1:])), np.cumsum(X[i], 0)]); n = d["past"][i]; R[i] = (pz.PRIOR * pop + total[n]) / (pz.PRIOR + n)[:, None, None, None]
    v, U = np.linalg.eigh(R); keep = v > v[..., -1:] * 1e-8; W = (U * np.where(keep, 1 / np.sqrt(np.where(keep, v, 1)), 0)[..., None, :]) @ np.swapaxes(U, -1, -2); Z = W @ X @ W; return (Z + np.swapaxes(Z, -1, -2)) / 2
def predict_fold(D, target, held, pipe, how, y=None):
    """Predictions for the held-out people of `target`. how: base or same (same dataset), transfer (other dataset only), both."""
    d = D[target]; test = np.isin(d["who"], held); train = np.setdiff1d(d["ids"], held); kind = PIPES[pipe][1]; Xs, ys, ws, us = [], [], [], []
    def ready(s, people, M, pop=None): X = inputs(D[s], pipe, M); pop = X[np.isin(D[s]["who"], people)].mean(0) if pop is None else pop; return (X if how == "base" else align(X, D[s], pop)), pop
    if how == "transfer":
        o = other(target); M = cleaner(D[o], D[o]["ids"], kind); Xo, pop = ready(o, D[o]["ids"], M); Xt, _ = ready(target, None, M, pop); parts = [(o, Xo, np.ones(len(Xo), bool))]
    else:
        Xt, _ = ready(target, train, cleaner(d, train, kind)); parts = [(target, Xt, ~test)]
        if how == "both": o = other(target); parts.append((o, ready(o, D[o]["ids"], cleaner(D[o], D[o]["ids"], kind))[0], np.ones(len(D[o]["y"]), bool)))
    for s, X, ok in parts: Xs.append(X); ys.append(D[s]["y"] if s != target or y is None else y); ws.append(D[s]["who"]); us.append(ok & D[s]["use"])
    assert not set(np.concatenate(ws)[np.concatenate(us)]) & set(held); m = eb.fit(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), 2, np.concatenate(us)); return test, eb.predict(m, Xt[test])
DATA = {}
def share(d): os.nice(10); DATA.update(d)
def job(a): target, k, pipe, how = a; return a, *predict_fold(DATA, target, folds_of(target)[k], pipe, how)
def run(D, jobs):
    P = {}
    with mp.get_context("spawn").Pool(WORKERS, share, (D,)) as pool:
        for (t, k, pipe, how), test, p in pool.imap_unordered(job, [(t, k, pipe, how) for t, pipe, how in jobs for k in range(eb.N_FOLDS)]): P.setdefault(f"{t}|{pipe}|{how}", np.full(len(test), -1))[test] = p
    return P
def shuffled(a):
    """Scores with left and right shuffled inside each sitting, for one fold; alignment uses no labels, so inputs stay the same."""
    k, n = a; d = DATA["openbmi"]; held = folds_of("openbmi")[k]; test = np.isin(d["who"], held); X = align(*(lambda X: (X, d, X[~test].mean(0)))(inputs(d, "move", np.eye(len(COMMON))))); key = np.char.add(d["who"].astype(str), d["sitting"].astype(str)); out = []
    for s in range(n): y = eb.shuffle_within(d["y"], key, np.random.default_rng([eb.SEED, s])); p = eb.predict(eb.fit(X, y, d["who"], 2, ~test & d["use"]), X[test]); out.append({q: r["balanced"] for q, r in eb.person_scores(y[test], np.where(d["score"][test], p, -1), d["who"][test], 2).items()})
    return out

# ---------- scores ----------
def people_scores(d, p, mask=None): return eb.person_scores(d["y"], np.where(d["score"] if mask is None else mask, p, -1), d["who"], 2)
def wide(v): v = np.asarray(v); m = v.mean(); return [float(m + WIDEN * (q - m)) for q in ec.interval(v)]
def table(per): b = np.array([v["balanced"] for v in per.values()]); return dict(balanced=float(b.mean()), ci95=ec.interval(b), wide=wide(b), recall=np.mean([v["recall"] for v in per.values()], 0).tolist(), people=len(b), above_half=int((b > .5).sum()))
def change(a, b): v = np.array([a[p]["balanced"] - b[p]["balanced"] for p in b]); return dict(change=float(v.mean()), ci95=ec.interval(v), wide=wide(v), better=int((v > 0).sum()), worse=int((v < 0).sum()))
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
CODE = ["scripts/run_openbmi.py", "scripts/openbmi.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/openbmi_split.json", "configs/openbmi_sha256.txt", "configs/physionet_split.json", "docs/OPENBMI_PLAN.md", "results/personalize_v1/predictions.csv"]
def settings(): return json.loads(json.dumps(dict(name="openbmi_v1", plan="docs/OPENBMI_PLAN.md", layouts=LAY, pairs=PAIRS, pipes=PIPES, muscle_bands=MUSCLE_BANDS, warmup=WARMUP, prior=pz.PRIOR, widen=WIDEN, n_shuffle=N_SHUFFLE, seed=eb.SEED, folds={s: folds_of(s) for s in SETS}, code_sha256={p: sha(p) for p in CODE})))
def save(name, out, P, D):
    json.dump(out, open(OUT / f"{name}.json", "w"), indent=1); np.savez_compressed(OUT / f"{name}_predictions.npz", **{k.replace("|", "__"): v for k, v in P.items()}, **{f"{s}__{k}": d[k] for s, d in D.items() for k in ("who", "y", "sitting", "trial", "score")})

def step_a(D):
    d = D["openbmi"]; P = run(D, [("openbmi", a, h) for a in PIPES for h in ("base", "same")]); lda = lambda Z: ec.cv_lda(Z, d["y"], d["who"], folds_of("openbmi")); P["openbmi|eyes_only"], P["openbmi|muscles_only"] = lda(d["eye"]), lda(d["muscle"])
    per = {k: people_scores(d, p) for k, p in P.items()}; q = lambda a, h="same": per[f"openbmi|{a}|{h}"]
    with mp.get_context("spawn").Pool(WORKERS, share, (D,)) as pool: null = pool.map(shuffled, [(k, N_SHUFFLE) for k in range(eb.N_FOLDS)], chunksize=1)
    null = [float(np.mean([v for f in null for v in f[s].values()])) for s in range(N_SHUFFLE)]; T = {k: table(v) for k, v in per.items()}; T |= {f"openbmi|move|same|session{s+1}": table(people_scores(d, P["openbmi|move|same"], d["score"] & (d["sitting"] == s))) for s in (0, 1)}; T["openbmi|move|same|every trial"] = table(people_scores(d, P["openbmi|move|same"], d["use"]))
    C = dict(aligned_minus_base=change(q("move"), q("move", "base")), eyes_removed=change(q("move_eyeclean"), q("move")), back_removed=change(q("move_backclean"), q("move")), move_minus_back=change(q("move"), q("back")), move_minus_front=change(q("move"), q("front"))); head = T["openbmi|move|same"]; p = (1 + sum(v >= head["balanced"] for v in null)) / (N_SHUFFLE + 1)
    ag = {n: list(ec.agreement(P["openbmi|move|same"][d["score"]], P[f"openbmi|{n}"][d["score"]], d["y"][d["score"]], d["who"][d["score"]]).values()) for n in ("eyes_only", "muscles_only")}
    lines = dict(above_chance=head["wide"][0] > .5, beats_shuffles=p <= .05, survives_eye_removal=C["eyes_removed"]["change"] > -.03, beats_back=C["move_minus_back"]["wide"][0] > 0, precue_clean=T["openbmi|move_precue|same"]["wide"][0] <= .5)
    return dict(tables=T, changes=C, shuffles=dict(mean=float(np.mean(null)), max=max(null), p=p), agreement={n: dict(mean=float(np.mean(v)), ci95=ec.interval(v), wide=wide(v)) for n, v in ag.items()}, lines=lines, reproduced=all(lines.values()), may_include_movement=T["openbmi|muscles_only"]["wide"][0] > .5, go_on=lines["above_chance"] and lines["beats_shuffles"] and lines["precue_clean"]), P, per
def step_b(D, check=True):
    four = ("move", "move_eyeclean", "move_backclean", "move_precue"); P = run(D, [(t, a, h) for t in SETS for a in four for h in ("same", "transfer", "both")]); d = D["physionet"]
    if check:
        old = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); assert [r["person"] for r in old] == list(d["who"]) and [int(r["label"]) for r in old] == list(d["y"])
        for a, b in (("move", "motor8:align"), ("move_eyeclean", "motor8_eyeclean:align"), ("move_precue", "motor8_precue:align")): assert [int(r[b]) for r in old] == list(P[f"physionet|{a}|same"]), f"{a} does not reproduce our earlier result"
    per = {k: people_scores(D[k.split("|")[0]], p) for k, p in P.items()}; T = {k: table(v) for k, v in per.items()}; C, verdict = {}, {}
    for t in SETS:
        for a in four: C |= {f"{t}|{a}|{h} minus same": change(per[f"{t}|{a}|{h}"], per[f"{t}|{a}|same"]) for h in ("both", "transfer")}
        C |= {f"{t}|{h}|{a} minus move": change(per[f"{t}|{a}|{h}"], per[f"{t}|move|{h}"]) for h in ("same", "transfer", "both") for a in ("move_eyeclean", "move_backclean")}
        g, e = C[f"{t}|move|both minus same"], C[f"{t}|both|move_eyeclean minus move"]; verdict[t] = dict(gain=g, eyes_removed=e["change"], combining_helps=g["wide"][0] > 0 and e["change"] > -.03)
    return dict(tables=T, changes=C, primary=verdict), P, per

if __name__ == "__main__":
    os.nice(10); what = sys.argv[1]; t0 = time.time()
    if not json.loads((ROOT / "results/openbmi_audit/summary.json").read_text())["passed"]: sys.exit("STOPPED: the OpenBMI audit failed (shared trial order). See docs/OPENBMI_REPORT.md. A new test design needs approval first.")
    if what == "features":
        with mp.get_context("spawn").Pool(WORKERS) as pool:
            for i, _ in enumerate(pool.imap_unordered(make, [(s, p) for s, q in (("openbmi", ob), ("physionet", eb)) for p in q.SPLIT["development"]]), 1): i % 20 == 0 and print(i, f"{time.time()-t0:.0f}s", flush=True)
    elif what == "--lock": assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/openbmi_v1.json"))
    else:
        assert json.loads(CFG.read_text()) == settings(), "code or settings differ from the locked config"; name = f"step_{what.lower()}"; assert not (OUT / f"{name}.json").exists(), "already run once"
        if what == "B": assert json.loads((OUT / "step_a.json").read_text())["go_on"], "step A said stop"
        D = {s: load(s) for s in (SETS[:1] if what == "A" else SETS)}; out, P, per = dict(A=step_a, B=step_b)[what](D); out["provenance"] = dict(config_sha256=sha("configs/openbmi_v1.json"), seconds=round(time.time() - t0)); json.dump(per, open(OUT / f"{name}_per_person.json", "w")); save(name, out, P, D); print(f"done {time.time()-t0:.0f}s")
