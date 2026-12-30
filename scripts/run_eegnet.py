"""EEGNet against aligned LDA (docs/EEGNET_PLAN.md). Development people only.
Recording 1 (run 4) calibrates; recordings 2 and 3 (runs 8, 12) are scored, first-of-pair trials only."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, sys, tempfile, time
import numpy as np, torch
from scipy.stats import wilcoxon
import eeg_baseline as eb, eye_check as ec, personalize as pz, eegnet as en
torch.set_num_threads(1)

ROOT = eb.ROOT; CFG = ROOT / "configs/eegnet_v1.json"; OUT = ROOT / "results/eegnet_v1"
DROPOUT, EPOCHS = [.25, .5], [10, 30, 90]                 # chosen inside the training people
SEEDS, INNER_SEEDS, INNER, BATCH, LR = 5, 2, 3, 64, 1e-3
PULL, FT_STEPS, FT_LR = [1, 10, 100, 1000], 60, .003      # fine-tuning; pull strength chosen inside the training people
N_SHUFFLE, LIMIT, CHUNK = 20, .03, 32
MAIN = "motor8"; PIPES = {**pz.PIPES, "motor8_unaligned": ("motor8", None, "post")}
SECONDARY = [["motor8:eegnet_ft", "motor8:lda_pers"], ["motor8:eegnet_ft", "motor8:eegnet"], ["motor8:eegnet", "motor8_unaligned:eegnet"]]  # Holm, one-sided paired Wilcoxon (approximate)

# ---------- input ----------
def whitener(d, pop):
    """Same label-free alignment as pz.align, returned as a matrix per trial so it can be applied to signals."""
    v, U = np.linalg.eigh(pz.reference(d, pop)); keep = v > v[..., -1:] * 1e-8; return (U * np.where(keep, 1 / np.sqrt(np.where(keep, v, 1)), 0)[..., None, :]) @ np.swapaxes(U, -1, -2)
def network_input(d, train, aligned=True):
    """Each trial scaled by its own power, then aligned. The population average comes from the people in `train` only."""
    s = d["signal"].astype(float)  # double precision: rounding would otherwise revive the direction removed by re-referencing
    C = s @ s.transpose(0, 2, 1) / s.shape[2]; tr = np.trace(C, axis1=1, axis2=2)[:, None, None]; s = s / np.sqrt(tr)
    if not aligned: return torch.from_numpy((s * s.shape[1] ** .5).astype(np.float32))
    e = {**d, "X": (C / tr)[:, None]}; return torch.from_numpy((whitener(e, e["X"][np.isin(d["who"], train)].mean(0))[:, 0] @ s).astype(np.float32))

# ---------- population model ----------
def take(M, i): return tuple({k: v[i] for k, v in Q.items()} for Q in M)
def train_population(X, d, train, dropout, seeds, epochs, seed):
    """First-of-pair trials of the people in `train`. Returns {epochs: (weights, stored normalization)}, models ordered dropout x start."""
    i = np.flatnonzero(np.isin(d["who"], train) & (d["trial"] % 2 == 0)); y = torch.from_numpy(d["y"][i].astype(np.int64)); w = torch.from_numpy(eb.weights(d["y"][i], d["who"][i]) * len(i)).float(); X = X[i]; A = en.time_stats(X)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = len(dropout) * seeds; P, S = en.init(seeds, X.shape[1], X.shape[2], g); P, S = ({k: v.repeat(len(dropout), *[1] * (v.ndim - 1)) for k, v in Q.items()} for Q in (P, S))
    P = {k: v.requires_grad_() for k, v in P.items()}; o = torch.optim.Adam(P.values(), lr=LR); p = torch.tensor(dropout).repeat_interleave(seeds)[None, :, None, None]; out = {}
    for e in range(1, max(epochs) + 1):
        for b in torch.randperm(len(i), generator=g).split(BATCH)[:len(i) // BATCH]:
            o.zero_grad(); L = en.forward(P, S, X[b][None].expand(m, -1, -1, -1), p, (A[0][b], A[1][b])); (en.loss(L, y[b].expand(m, -1), w[b].expand(m, -1)) / BATCH).sum().backward(); o.step(); en.constrain(P)
        if e in epochs: out[e] = tuple({k: v.detach().clone() for k, v in Q.items()} for Q in (P, S))
    return out
@torch.no_grad()
def logits(M, X):
    """(models, trials): evidence for right minus left. Stored normalization only, so trials cannot influence each other."""
    m = len(M[0]["bias"]); return torch.cat([(lambda L: L[..., 1] - L[..., 0])(en.forward(*M, x[None].expand(m, -1, -1, -1))) for x in X.split(128)], 1).numpy()

# ---------- fine-tuning ----------
def fine_tune(M, X, y, w, pull):
    """One model per row of X (models, trials, chans, t). Normalization stays as stored; weights are pulled toward the population model."""
    P0, S = M; P = {k: v.clone().requires_grad_() for k, v in P0.items()}; o = torch.optim.Adam(P.values(), lr=FT_LR); before = {k: v.clone() for k, v in S.items()}
    for s in range(FT_STEPS):
        for q in o.param_groups: q["lr"] = FT_LR * (1 - s / FT_STEPS)
        o.zero_grad(); (en.loss(en.forward(P, S, X), y, w) + pull * sum(((P[k] - P0[k]) ** 2).reshape(len(pull), -1).sum(1) for k in P)).sum().backward(); o.step(); en.constrain(P)
    assert all(torch.equal(before[k], S[k]) for k in S); return {k: v.detach() for k, v in P.items()}, S
def tuned_logits(M, X, d, people, pulls, labels=None):
    """(pulls, trials): a copy of every model is tuned on each person's recording 1, then averaged over starts. NaN for other people."""
    y = d["y"] if labels is None else labels; n = len(M[0]["bias"]); out = np.full((len(pulls), len(y)), np.nan); jobs = [(p, k, s) for p in people for k in range(len(pulls)) for s in range(n)]; res = {}
    for c in range(0, len(jobs), CHUNK):
        J = jobs[c:c + CHUNK]; I = [np.flatnonzero((d["who"] == p) & (d["run"] == 0)) for p, _, _ in J]; Q = fine_tune(take(M, [s for *_, s in J]), torch.stack([X[i] for i in I]), torch.from_numpy(np.stack([y[i] for i in I]).astype(np.int64)), torch.from_numpy(np.stack([pz.cal_weights(y[i]) for i in I])).float(), torch.tensor([float(pulls[k]) for _, k, _ in J]))
        with torch.no_grad(): L = en.forward(*Q, torch.stack([X[np.flatnonzero(d["who"] == p)] for p, _, _ in J]))
        for j, l in zip(J, (L[..., 1] - L[..., 0]).numpy()): res[j] = l
    for p in people:
        for k in range(len(pulls)): out[k, d["who"] == p] = np.mean([res[p, k, s] for s in range(n)], 0)
    return out

# ---------- choosing settings: training people only, some playing the part of new people ----------
late = lambda d, people: np.isin(d["who"], people) & (d["run"] > 0) & (d["trial"] % 2 == 0)
def inner_split(d, held, k): t = np.setdiff1d(np.unique(d["who"]), held); new = t[k::INNER]; return np.setdiff1d(t, new), new
def try_population(d, held, k, seed):
    fit, new = inner_split(d, held, k); X = network_input(d, fit); M = train_population(X, d, fit, DROPOUT, INNER_SEEDS, EPOCHS, seed); i = late(d, new); g = np.zeros((len(DROPOUT), len(EPOCHS)))
    for b, e in enumerate(EPOCHS):
        L = logits(M[e], X[i]).reshape(len(DROPOUT), INNER_SEEDS, -1).mean(1); g[:, b] = [pz.score_loss(l, d["y"][i], d["who"][i]) for l in L]
    return g, M
def try_pulls(d, held, k, M, a, e):
    fit, new = inner_split(d, held, k); i = late(d, new); L = tuned_logits(take(M[e], slice(a * INNER_SEEDS, (a + 1) * INNER_SEEDS)), network_input(d, fit), d, new, PULL); return np.array([pz.score_loss(l[i], d["y"][i], d["who"][i]) for l in L])

def final(d, held, s, seed, aligned=True):
    """Predictions for the held-out people: calibration-free on every trial, fine-tuned on recordings 2 and 3 only. -1 elsewhere."""
    train = np.setdiff1d(np.unique(d["who"]), held); X = network_input(d, train, aligned); M = train_population(X, d, train, [s["dropout"]], SEEDS, [s["epochs"]], seed)[s["epochs"]]; sub = np.isin(d["who"], held); a, b = np.full(len(sub), -1), np.full(len(sub), -1)
    a[sub] = logits(M, X[sub]).mean(0) > 0; i = sub & (d["run"] > 0); b[i] = tuned_logits(M, X, d, held, [s["pull"]])[0, i] > 0; return dict(eegnet=a, eegnet_ft=b), M
def scrambled(d, held, s, M, r):
    y = d["y"].copy(); rng = np.random.default_rng([eb.SEED, r]); X = network_input(d, np.setdiff1d(np.unique(d["who"]), held)); i = np.isin(d["who"], held) & (d["run"] > 0); q = np.full(len(y), -1)
    for h in held: c = np.flatnonzero((d["who"] == h) & (d["run"] == 0)); y[c] = y[rng.permutation(c)]
    q[i] = tuned_logits(M, X, d, held, [s["pull"]], y)[0, i] > 0; return q

# ---------- running it ----------
def one(p):
    ix = [eb.CHANNELS.index(c) for c in pz.SUB]; out = {"post": [], "pre": []}
    for x, cues, _ in eb.load_person(p):
        f = ec.causal(x - x.mean(0), ec.MOVE)[ix]
        for w in out: lo, hi = eb.WINDOWS[w]; out[w].append(np.stack([f[:, c + lo:c + hi] for c in cues]))
    return tuple(np.concatenate(out[w]).astype(np.float32) for w in ("post", "pre"))
G = {}
def share(D, tmp): pz.D.update(D); G.update(tmp=tmp)
def data(pipe, held):
    layout, kind, window = PIPES[pipe]; D = pz.D; names = eb.LAYOUTS[layout]; n = len(names); M = ec.cleaner(dict(broad=D["broad"]), ~np.isin(D["ids"], held), kind) if kind else np.eye(64)
    A = (np.eye(n) - 1 / n) @ M[np.ix_([eb.CHANNELS.index(c) for c in names], [eb.CHANNELS.index(c) for c in pz.SUB])]; return dict(signal=A @ np.load(f"{G['tmp']}/{window}.npy", mmap_mode="r"), **{k: D[k] for k in ("y", "who", "run", "trial")})
def work(a):
    kind, pipe, k, folds, x = a; held = np.array(folds[k])
    if kind == "lda": r = pz.job((pipe, k, folds, 0))[2]["pred"]
    elif kind == "population": r = try_population(data(pipe, held), held, x, 100 * k + x)
    elif kind == "pull": r = try_pulls(data(pipe, held), held, *x)
    elif kind == "final": r = final(data(pipe, held), held, x, 5000 + k, "unaligned" not in pipe)
    else: r = scrambled(data(pipe, held), held, *x)
    return (kind, pipe, k), r
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def settings():
    return dict(name="eegnet_v1", primary="movement-8, runs 8 and 12, first-of-pair: eegnet minus aligned LDA; wins only if the whole 95% paired interval is above 0, removing eye signals costs eegnet less than 3 points, and with eye signals removed from both it still leads on average",
        network=dict(F1=en.F1, D=en.DEPTH, F2=en.F2, kernel=en.KERNEL, kernel2=en.KERNEL2, pool1=en.POOL1, pool2=en.POOL2, max_spatial=en.MAX_SPATIAL, max_dense=en.MAX_DENSE), dropout=DROPOUT, epochs=EPOCHS, seeds=SEEDS, inner_seeds=INNER_SEEDS, inner=INNER, batch=BATCH, lr=LR, pull=PULL, ft_steps=FT_STEPS, ft_lr=FT_LR, n_shuffle=N_SHUFFLE,
        settings_from="chosen per fold on the main pipeline, reused by every control", pipes=PIPES, secondary=SECONDARY, folds=eb.make_folds(), seed=eb.SEED, torch=torch.__version__,
        code_sha256={p: sha(p) for p in ("scripts/run_eegnet.py", "scripts/eegnet.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "results/personalize_v1/predictions.csv", "results/eye_check_v1/predictions.csv")})

def main(check=True, workers=9):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn"); K = range(len(folds)); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True)
    with ctx.Pool(6) as pool: parts = pool.map(pz.one, ids, chunksize=2); sig = pool.map(one, ids, chunksize=2)
    D = dict(ids=ids, post=np.concatenate([p[0] for p in parts]), pre=np.concatenate([p[1] for p in parts]), y=np.concatenate([p[2] for p in parts]), broad=np.stack([p[3] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids))); pz.D.update(D); n = len(D["y"])
    P, sh = {}, np.full((N_SHUFFLE, n), -1); say("signals")
    with tempfile.TemporaryDirectory() as tmp:
        for w, name in enumerate(("post", "pre")): np.save(f"{tmp}/{name}.npy", np.concatenate([s[w] for s in sig]))
        with ctx.Pool(workers, share, (D, tmp)) as pool:
            for (_, pipe, k), r in pool.imap_unordered(work, [("lda", a, k, folds, None) for a in pz.PIPES for k in K]):
                i = np.isin(D["who"], folds[k])
                for m in ("align", "lda_pers"): P.setdefault(f"{pipe}:{m}", np.full(n, -1))[i] = r[m][i]
            if check:
                old = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); assert all([int(r[c]) for r in old] == list(P[c]) for c in P), "aligned LDA does not reproduce its saved predictions"
            say("aligned LDA"); tried = pool.map(work, [("population", MAIN, k, folds, j) for k in K for j in range(INNER)], chunksize=1); S = []
            for k in K: g = sum(tried[k * INNER + j][1][0] for j in range(INNER)); a, b = np.unravel_index(g.argmin(), g.shape); S.append(dict(dropout=DROPOUT[a], epochs=EPOCHS[b], a=int(a)))
            say("network settings"); pulls = pool.map(work, [("pull", MAIN, k, folds, (j, tried[k * INNER + j][1][1], S[k]["a"], S[k]["epochs"])) for k in K for j in range(INNER)], chunksize=1)
            for k in K: S[k]["pull"] = PULL[int(sum(pulls[k * INNER + j][1] for j in range(INNER)).argmin())]
            say("fine-tuning settings"); models = {}
            for (_, pipe, k), (r, M) in pool.imap_unordered(work, [("final", a, k, folds, S[k]) for a in PIPES for k in K]):
                i = np.isin(D["who"], folds[k]); models[pipe, k] = M
                for m in r: P.setdefault(f"{pipe}:{m}", np.full(n, -1))[i] = r[m][i]
            say("networks"); todo = [(k, r) for k in K for r in range(N_SHUFFLE)]
            for (k, r), (_, q) in zip(todo, pool.imap(work, [("scrambled", MAIN, k, folds, (S[k], models[MAIN, k], r)) for k, r in todo])): i = np.isin(D["who"], folds[k]); sh[r, i] = q[i]
    say("scrambled labels")
    with open(OUT / "predictions.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "trial", "label", *P]); w.writerows([D["who"][i], eb.RUNS[D["run"][i]], D["trial"][i] + 1, D["y"][i], *(int(q[i]) for q in P.values())] for i in range(n))
    first = D["trial"] % 2 == 0; eye = np.full(n, -1); eye[first] = [int(r["eye_only"]) for r in csv.DictReader(open(ROOT / "results/eye_check_v1/predictions.csv"))]; per, R = {}, {}
    for c, p in P.items():
        for tag, runs in (("later", (1, 2)), ("rec1", (0,))):
            s = pz.scores(p, runs)
            if s: b = np.array([v["balanced"] for v in s.values()]); per[f"{c}:{tag}"] = s; R[f"{c}:{tag}"] = dict(balanced=float(b.mean()), ci95=ec.interval(b), recall=np.mean([v["recall"] for v in s.values()], 0).tolist(), people=len(s), people_above_half=int((b > .5).sum()))
    B = {c: np.array([v["balanced"] for v in per[f"{c}:later"].values()]) for c in P}; ch = {}
    for a in pz.PIPES:
        for x, y in (("eegnet", "align"), ("eegnet_ft", "lda_pers"), ("eegnet_ft", "eegnet")): ch[f"{a}: {x} minus {y}"] = ec.paired(B[f"{a}:{x}"], B[f"{a}:{y}"])
    for l in ("motor8", "unicorn"):
        for m in ("align", "lda_pers", "eegnet", "eegnet_ft"): ch[f"{l} eyes removed: {m}"] = ec.paired(B[f"{l}_eyeclean:{m}"], B[f"{l}:{m}"])
    for m in ("eegnet", "eegnet_ft"): ch[f"alignment helps {m}"] = ec.paired(B[f"motor8:{m}"], B[f"motor8_unaligned:{m}"])
    i = first & (D["run"] > 0); agree = {}
    for l in ("motor8", "unicorn"):
        for m in ("align", "lda_pers", "eegnet", "eegnet_ft"): v = list(ec.agreement(P[f"{l}:{m}"][i], eye[i], D["y"][i], D["who"][i]).values()); agree[f"{l}:{m}"] = dict(mean=float(np.mean(v)), ci95=ec.interval(v), people=len(v))
    raw = [float(wilcoxon(B[a] - B[b], alternative="greater").pvalue) for a, b in SECONDARY]; adj, hi = [0] * len(raw), 0
    for r, j in enumerate(np.argsort(raw)): hi = max(hi, min(1, raw[j] * (len(raw) - r))); adj[j] = hi
    g, e, c = ch["motor8: eegnet minus align"], ch["motor8 eyes removed: eegnet"], ch["motor8_eyeclean: eegnet minus align"]; ok = dict(interval_above_zero=g["ci95"][0] > 0, passes_eye_check=e["change"] > -LIMIT, leads_without_eyes=c["change"] > 0); null = [float(np.mean([v["balanced"] for v in pz.scores(q, (1, 2)).values()])) for q in sh]
    out = dict(models=R, changes=ch, primary=dict(gain=g, eyes_removed=e, gain_without_eyes=c, **ok, wins=all(ok.values())), scrambled_calibration=dict(mean=float(np.mean(null)), min=min(null), max=max(null)), agreement=agree, secondary=[dict(a=a, b=b, p=p, p_holm=q) for (a, b), p, q in zip(SECONDARY, raw, adj)], chosen=S, provenance=dict(config_sha256=sha("configs/eegnet_v1.json"), seconds=round(time.time() - t0)))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump(per, open(OUT / "per_person.json", "w")); json.dump(null, open(OUT / "scrambled_calibration.json", "w")); say("done")

if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/eegnet_v1.json"))
    else: main()
