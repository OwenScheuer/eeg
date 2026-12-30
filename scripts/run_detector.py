"""Step 1 of the two-stage plan: does the new imagining detector beat live v1's? (docs/TWO_STAGE_PLAN.md). Development people only.
Same folds, training windows, weights and alignment as live v1; the only change is the strength input."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, json, multiprocessing as mp, sys, tempfile, time
import numpy as np
from sklearn.covariance import ledoit_wolf
import eeg_baseline as eb, eye_check as ec, personalize as pz, run_calibration as rc, live, detector, run_live as rl

ROOT = eb.ROOT; CFG = ROOT / "configs/detector_v1.json"; OUT = ROOT / "results/detector_v1"
SUB = [c for c in eb.CHANNELS if c in set(eb.LAYOUTS["motor8"]) | set(eb.LAYOUTS["back8"]) | ec.six("eye") | ec.six("back")]
MAIN = "motor8"; PIPES = {"motor8": ("motor8", None), "motor8_eyeclean": ("motor8", "eye"), "motor8_backclean": ("motor8", "back"), "back8": ("back8", None)}
SKIP = 80                                     # scored windows lie inside one period and skip its first 1/2 s


WIDEN = 1.5                                   # on pure noise the ranges over people came out about 1.5 times too narrow (people in a fold share a model), so passing needs this much more
def careful(new, old):
    """ec.paired plus the same range widened around the average. 'clear' needs the widened range above 0."""
    q = ec.paired(new, old); m = q["change"]; q["wide"] = [m + WIDEN * (v - m) for v in q["ci95"]]; q["clear"] = q["wide"][0] > 0; return q

# ---------- data ----------
def load(person):
    """([(signal of the needed sensors, period starts, period ends, codes)] per recording, average covariance for cleaning)."""
    runs = eb.load_person(person); recs = []          # load_person refuses anyone outside the development list
    for (x, *_), (_, a, b, code) in zip(runs, rl.load(person)): recs.append((x[[eb.CHANNELS.index(c) for c in SUB]], a, b, code))
    return recs, pz.one(person)[3]
def mixer(D, pipe, held):
    layout, kind = PIPES[pipe]; names = eb.LAYOUTS[layout]; n = len(names); ix = eb.CHANNELS.index; M = ec.cleaner(dict(broad=D["broad"]), ~np.isin(D["ids"], held), kind) if kind else np.eye(64)
    rest = [c for c in eb.CHANNELS if c not in SUB]; M = M[[ix(c) for c in names]]; assert not np.abs(M[:, [ix(c) for c in rest]]).any(); return (np.eye(n) - 1 / n) @ M[:, [ix(c) for c in SUB]]
def windows(A, x):
    E, C, s = zip(*detector.Signal(A)(x, 0)); return np.array(E), np.stack(C), np.stack(s)
def relative(strengths, N):
    """Strength minus its average over the last 30 s of windows that ended before this one began. N: how many such windows exist, from rl.earlier. Matches detector.Decoder."""
    flat = np.concatenate(strengths); c = np.concatenate([np.zeros((1, flat.shape[1])), np.cumsum(flat, 0)]); out = []
    for s, n in zip(strengths, N): k = np.minimum(n, detector.MEMORY); out.append(np.where((k >= detector.NEED)[:, None], s - (c[n] - c[n - k]) / np.maximum(k, 1)[:, None], 0))
    return out
def person_windows(A, recs):
    """rl.person_windows with all windows kept, plus relative strength."""
    E, C, s = zip(*(windows(A, r[0]) for r in recs)); S, N = rl.earlier(C); rel = relative(s, N); rows = [(r, w, c, t) for r, rec in enumerate(recs) for w, c, t in rl.training_rows(E[r], rec[1], rec[3])]
    return dict(X=np.stack([C[r][w] for r, w, *_ in rows]), S=np.stack([S[r][w] for r, w, *_ in rows]), n=np.array([N[r][w] for r, w, *_ in rows]), rel=np.stack([rel[r][w] for r, w, *_ in rows]), code=np.array([c for *_, c, _ in rows]), trial=np.array([t for *_, t in rows]), sum=sum(c.sum(0) for c in C), count=sum(map(len, C)), E=E, C=C, R=rel)

# ---------- model ----------
def lda(Z, y, w):
    """The shrinkage LDA of eeg_baseline.fit, on ready-made inputs."""
    mu = w @ Z; sd = np.sqrt(w @ (Z - mu) ** 2); Z = (Z - mu) / sd; m = np.stack([w[y == c] @ Z[y == c] / w[y == c].sum() for c in (0, 1)])
    S, _ = ledoit_wolf((Z - m[y]) * np.sqrt(w * len(w))[:, None], assume_centered=True); coef = np.linalg.solve(S, m.T).T; return dict(mu=mu, sd=sd, coef=coef, bias=-.5 * (coef * m).sum(1))
def fit(W, people, names, A):
    """Two models that differ only in the detector: live v1's, and the same with strength added. Both keep live v1's hand classifier."""
    old = rl.fit(W, people, names, A); X = np.concatenate([rc.whiten(W[p]["X"], rl.ref(old["pop"], W[p]["S"], W[p]["n"])) for p in people]); y = (np.concatenate([W[p]["code"] for p in people]) > 0).astype(int); who = np.repeat(people, [len(W[p]["n"]) for p in people])
    Z = np.concatenate([eb.features(X, old["move"]["F"]), np.concatenate([W[p]["rel"] for p in people])], 1); return old, {**old, "move": dict(F=old["move"]["F"], **lda(Z, y, eb.weights(y, who)))}
def evidence(W, models):
    """For each model, per recording: (detector output, hand output) for every window of a person."""
    out = [[] for _ in models]; pop = models[0]["pop"]; assert all(m["pop"] is pop and m["hand"] is models[0]["hand"] for m in models)
    for C, S, N, rel in zip(W["C"], *rl.earlier(W["C"]), W["R"]):
        X = rc.whiten(C, rl.ref(pop, S, N)); h = live.readout(models[0]["hand"], X)
        for o, m in zip(out, models): o.append((detector.score(m["move"], X, rel), h))
    return out

# ---------- scoring ----------
def periods(ends, move, a, b):
    """Average detector output per period."""
    return np.array([move[(ends >= s + SKIP + live.WIN) & (ends <= e)].mean() for s, e in zip(a, b)])
def separation(rest, imagining):
    """How often an imagining period scores higher than a rest period; ties count half."""
    d = np.asarray(imagining)[:, None] - np.asarray(rest)[None]; return float(((d > 0) + .5 * (d == 0)).mean())
def person_scores(E, W, recs):
    m = [periods(W["E"][r], E[r][0], *recs[r][1:3]) for r in range(3)]; first = np.arange(30) // 2 % 2 == 0; code = [recs[r][3] > 0 for r in range(3)]; q = lambda keep: separation(np.concatenate([v[~c & keep] for v, c in zip(m, code)]), np.concatenate([v[c & keep] for v, c in zip(m, code)]))
    v, c = np.concatenate(m), np.concatenate(code); return dict(first=q(first), all=q(first | True), balanced=float(((v[c] > 0).mean() + (v[~c] <= 0).mean()) / 2))

G = {}
def share(D, tmp): G.update(D=D, tmp=tmp)
def signals(people): return {p: [tuple(z[f"{r}_{k}"] for k in "xabc") for r in range(3)] for p in people for z in [np.load(f"{G['tmp']}/{p}.npz")]}
def job(a):
    pipe, k, folds = a; D = G["D"]; held = folds[k]; ids = list(D["ids"]); recs = signals(ids); A = mixer(D, pipe, held); W = {p: person_windows(A, recs[p]) if p in held else {q: v for q, v in person_windows(A, recs[p]).items() if q not in "ECR"} for p in ids}; models = fit(W, np.setdiff1d(ids, held), SUB, A); out = {}
    for p in held: E = evidence(W[p], models); out[p] = dict(old=person_scores(E[0], W[p], recs[p]), new=person_scores(E[1], W[p], recs[p]), raw=[(E[0][r][0], E[1][r][0], E[0][r][1]) for r in range(3)])
    d = models[1]["move"]; return pipe, k, out, (d["coef"][1] - d["coef"][0])[-A.shape[0]:].tolist()
def prepare(load_one, ids, ctx, tmp):
    with ctx.Pool(6) as pool: parts = pool.map(load_one, ids, chunksize=2)
    recs = {p: q[0] for p, q in zip(ids, parts)}
    for p in ids: np.savez(f"{tmp}/{p}.npz", **{f"{r}_{k}": v for r, rec in enumerate(recs[p]) for k, v in zip("xabc", rec)})
    return recs, dict(ids=ids, broad=np.stack([q[1] for q in parts]))

def settings():
    return dict(name="detector_v1", gate="movement-8, first-of-pair trials and the rests before them: how often an imagining period scores above a rest period, per person. Gate opens if new minus old has its whole 95% range above 0, also after widening it 1.5 times",
        condition2="new detector on movement-8 minus new detector on the 8 back sensors, same measure and rule", widen=WIDEN, memory=detector.MEMORY, need=detector.NEED, skip=SKIP, pipes=PIPES, train_ends=rl.TRAIN_ENDS, folds=eb.make_folds(), seed=eb.SEED,
        code_sha256={p: rl.sha(p) for p in ("scripts/run_detector.py", "scripts/detector.py", "scripts/run_live.py", "scripts/live.py", "scripts/run_calibration.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "configs/live_v1.json")})
def main(check=True, load_one=load, workers=8):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn"); R, weight = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        recs, D = prepare(load_one, ids, ctx, tmp); print("signals", round(time.time() - t0), flush=True)
        with ctx.Pool(workers, share, (D, tmp)) as pool:
            for pipe, k, r, w in pool.imap_unordered(job, [(a, k, folds) for a in PIPES for k in range(len(folds))]): R.setdefault(pipe, {}).update(r); weight.setdefault(pipe, []).append(w)
    v = lambda pipe, which, m="first": np.array([R[pipe][p][which][m] for p in ids]); mean = lambda x: dict(mean=float(x.mean()), ci95=ec.interval(x))
    out = dict(tables={a: {f"{w}_{m}": mean(v(a, w, m)) for w in ("old", "new") for m in ("first", "all", "balanced")} for a in PIPES}, new_minus_old={a: {m: careful(v(a, "new", m), v(a, "old", m)) for m in ("first", "all", "balanced")} for a in PIPES},
        movement_minus_back={w: careful(v(MAIN, w), v("back8", w)) for w in ("new", "old")}, cleaned_minus_not={a: careful(v(a, "new"), v(MAIN, "new")) for a in ("motor8_eyeclean", "motor8_backclean")}, strength_weights={a: dict(zip(eb.LAYOUTS[PIPES[a][0]], np.mean(weight[a], 0).tolist())) for a in PIPES})
    out["gate_open"] = out["new_minus_old"][MAIN]["first"]["clear"]; out["condition2_met"] = out["movement_minus_back"]["new"]["clear"]
    if check:                                 # the old detector and the hand classifier must be live v1's, to rounding
        z = {a: np.load(rl.OUT / f"updates_{a}.npz") for a in ("motor8", "motor8_eyeclean")}; out["largest_difference_from_live_v1"] = max(float(np.abs(z[a][f"{p}_{eb.RUNS[r]}_{q}"] - R[a][p]["raw"][r][i]).max()) for a in z for p in ids for r in range(3) for q, i in (("move", 0), ("hand", 2)))
    out["provenance"] = dict(config_sha256=rl.sha("configs/detector_v1.json") if check else "rehearsal", seconds=round(time.time() - t0)); json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump({a: {p: {w: R[a][p][w] for w in ("old", "new")} for p in ids} for a in PIPES}, open(OUT / "per_person.json", "w"))
    for a in PIPES: np.savez_compressed(OUT / f"scores_{a}.npz", **{f"{p}_{eb.RUNS[r]}_{q}": R[a][p]["raw"][r][i].astype(np.float32) for p in ids for r in range(3) for i, q in enumerate(("old", "new", "hand"))})
    with open(OUT / "periods.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "period", "code", "start", "end"]); w.writerows([p, eb.RUNS[r], j, c, s, e] for p in ids for r in range(3) for j, (s, e, c) in enumerate(zip(*recs[p][r][1:])))
    return out
if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", rl.sha("configs/detector_v1.json"))
    else: o = main(); print(json.dumps({k: v for k, v in o.items()}, indent=1))
