"""Alignment, small MLP and personalization (docs/PERSONALIZATION_PLAN.md). Development people only.
Recording 1 (run 4) calibrates; recordings 2 and 3 (runs 8, 12) are scored, first-of-pair trials only."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, sys, time
import numpy as np, torch
from scipy.stats import wilcoxon
import eeg_baseline as eb, eye_check as ec
torch.set_num_threads(1)

ROOT = eb.ROOT; CFG = ROOT / "configs/personalize_v1.json"; OUT = ROOT / "results/personalize_v1"
PRIOR = 10                                    # alignment: the population average counts as this many trials
HIDDEN, SEEDS, LR = 16, 5, .01
WEIGHT_DECAY, EPOCHS = [3e-4, 3e-3, 3e-2], [30, 100, 300]      # MLP grid, chosen inside the training people
PULL, FT_STEPS, FT_LR = [.3, 1, 3, 10, 30, 100], 150, .02      # fine-tuning grid: pull toward the population weights
INNER, N_SHUFFLE, LIMIT = 3, 200, .03
MODELS = ["base", "align", "mlp", "mlp_pers", "lda_pers", "own", "mlp_pers30"]
PIPES = {"motor8": ("motor8", None, "post"), "motor8_eyeclean": ("motor8", "eye", "post"), "motor8_precue": ("motor8", None, "pre"), "unicorn": ("unicorn", None, "post"), "unicorn_eyeclean": ("unicorn", "eye", "post"), "unicorn_precue": ("unicorn", None, "pre")}
SUB = [c for c in eb.CHANNELS if c in set(eb.LAYOUTS["motor8"]) | set(eb.LAYOUTS["unicorn"]) | ec.six("eye")]
# Holm family, one-sided paired Wilcoxon (approximate): first beats second, movement-8. The last pair is scored on recording 3 only.
SECONDARY = [["align", "base"], ["mlp", "align"], ["lda_pers", "align"], ["mlp_pers", "lda_pers"], ["mlp_pers", "own"], ["mlp_pers30", "mlp_pers"]]

# ---------- alignment ----------
def reference(d, pop):
    """Per trial: mean covariance of that person's earlier trials, blended with the population mean. Only complete left/right pairs before the trial count, so the reference cannot hint at a pair partner."""
    R = np.empty_like(d["X"]); order = d["run"] * 15 + d["trial"]
    for p in np.unique(d["who"]):
        i = np.flatnonzero(d["who"] == p); assert (np.diff(order[i]) == 1).all() and order[i[0]] == 0
        total = np.concatenate([np.zeros((1, *d["X"].shape[1:])), np.cumsum(d["X"][i], 0)])
        for j, t in enumerate(i): n = j - d["trial"][t] % 2; R[t] = (PRIOR * pop + total[n]) / (PRIOR + n)
    return R
def align(d, pop):
    v, U = np.linalg.eigh(reference(d, pop)); keep = v > v[..., -1:] * 1e-8; W = (U * np.where(keep, 1 / np.sqrt(np.where(keep, v, 1)), 0)[..., None, :]) @ np.swapaxes(U, -1, -2)
    X = W @ d["X"] @ W; return (X + np.swapaxes(X, -1, -2)) / 2

# ---------- models: a batch of independent small models, trained together ----------
def net(P, Z):
    if len(P) == 2: return (Z @ P[0][..., None]).squeeze(-1) + P[1][:, None]
    A, b, w, c = P; return (torch.tanh(Z @ A.mT + b[:, None]) @ w[..., None]).squeeze(-1) + c[:, None]
def loss(P, Z, y, w): L = net(P, Z); return (w * torch.nn.functional.binary_cross_entropy_with_logits(L, y.expand_as(L), reduction="none")).sum(-1)
def penalty(P, P0=None):
    """Squared size of the weights, or squared distance from the starting model (offsets included)."""
    if P0 is None: return sum((p ** 2).reshape(len(p), -1).sum(1) for p in P[::2])
    return sum(((p - q) ** 2).reshape(len(p), -1).sum(1) for p, q in zip(P, P0))
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
def descend(P, objective, steps, lr, snaps=()):
    P = [p.clone().requires_grad_() for p in P]; o = torch.optim.Adam(P, lr=lr); out = {}
    for s in range(1, steps + 1):
        o.zero_grad(); objective(P).sum().backward(); o.step()
        if s in snaps: out[s] = [p.detach().clone() for p in P]
    return out if snaps else [p.detach() for p in P]
def train_mlp(Z, y, w, decays, epochs, seed):
    """{epochs: parameters} for every decay x random start; batch order: decay, then start."""
    g = torch.Generator().manual_seed(seed); k = Z.shape[1]; S = [torch.randn(SEEDS, HIDDEN, k, generator=g) / k ** .5, torch.zeros(SEEDS, HIDDEN), torch.randn(SEEDS, HIDDEN, generator=g) / HIDDEN ** .5, torch.zeros(SEEDS)]
    P = [s.repeat(len(decays), *[1] * (s.ndim - 1)) for s in S]; l2 = T(np.repeat(decays, SEEDS)); Z, y, w = T(Z)[None], T(y)[None], T(w)[None]
    return descend(P, lambda q: loss(q, Z, y, w) + l2 * penalty(q), max(epochs), LR, snaps=set(epochs))
def fine_tune(P0, Z, y, w, pull): return descend(P0, lambda q: loss(q, Z, y, w) + pull * penalty(q, P0), FT_STEPS, FT_LR)

def cal_weights(y):  # left and right count equally; weights sum to the number of trials
    n = np.bincount(y, minlength=2); return np.where(n[y] > 0, len(y) / 2 / n[y], 0)
def tuned_logits(P, Z, d, people, runs, pulls, labels=None):
    """Fine-tune a copy per person and pull. P: starts x ... Returns {(person, pull index): logits for all that person's trials}, averaged over starts."""
    n0 = len(P[0]); out = {}; pack = [(p, np.flatnonzero(d["who"] == p)) for p in people]; labels = d["y"] if labels is None else labels
    cal = [i[np.isin(d["run"][i], runs)] for _, i in pack]; m = len(pulls); assert len({len(c) for c in cal}) == 1
    rep = lambda a: np.repeat(np.stack(a), m * n0, 0); Zc, yc, wc = T(rep([Z[c] for c in cal])), T(rep([labels[c] for c in cal])), T(rep([cal_weights(labels[c]) for c in cal]))
    Q = fine_tune([q.repeat(len(pack) * m, *[1] * (q.ndim - 1)) for q in P], Zc, yc, wc, T(np.tile(np.repeat(pulls, n0), len(pack))))
    with torch.no_grad(): L = net(Q, T(rep([Z[i] for _, i in pack]))).reshape(len(pack), m, n0, -1).mean(2).numpy()
    return {(p, k): L[a, k] for a, (p, _) in enumerate(pack) for k in range(m)}
def logits(P, Z):
    with torch.no_grad(): return net(P, T(Z)[None]).numpy()
def score_loss(l, y, who): w = eb.weights(y, who); return float((w * np.logaddexp(0, np.where(y == 1, -l, l))).sum())

def population(d, train, seed, decay=None, epochs=None):
    """Align, fit CSP + LDA on first-of-pair trials of the people in `train`, and train the MLP on the same features."""
    use = np.isin(d["who"], train) & (d["trial"] % 2 == 0); X = align(d, d["X"][np.isin(d["who"], train)].mean(0)); m = eb.fit(X, d["y"], d["who"], 2, use); Z = (eb.features(X, m["F"]) - m["mu"]) / m["sd"]
    lda = [T(m["coef"][1] - m["coef"][0])[None], T([m["bias"][1] - m["bias"][0]])]
    P = train_mlp(Z[use], d["y"][use], eb.weights(d["y"][use], d["who"][use]), [decay] if decay else WEIGHT_DECAY, [epochs] if epochs else EPOCHS, seed); return Z, lda, P

def choose(d, train, seed):
    """Pick MLP and fine-tuning settings using training people only: some of them play the part of new people."""
    parts = [train[k::INNER] for k in range(INNER)]; pops = []; grid = np.zeros((len(WEIGHT_DECAY), len(EPOCHS))); late = (d["run"] > 0) & (d["trial"] % 2 == 0)
    for new in parts:
        Z, lda, P = population(d, np.setdiff1d(train, new), seed); i = np.isin(d["who"], new) & late; pops.append((new, Z, lda, P))
        for b, e in enumerate(EPOCHS):
            L = logits(P[e], Z[i]).reshape(len(WEIGHT_DECAY), SEEDS, -1).mean(1)
            for a in range(len(WEIGHT_DECAY)): grid[a, b] += score_loss(L[a], d["y"][i], d["who"][i])
    a, b = np.unravel_index(grid.argmin(), grid.shape); pull = np.zeros((2, len(PULL)))
    for new, Z, lda, P in pops:
        for r, start in enumerate(([q[a * SEEDS:(a + 1) * SEEDS] for q in P[EPOCHS[b]]], lda)):
            L = tuned_logits(start, Z, d, new, [0], PULL); full = np.zeros((len(PULL), len(d["y"])))
            for (p, k), l in L.items(): full[k, d["who"] == p] = l
            i = np.isin(d["who"], new) & late; pull[r] += [score_loss(full[k, i], d["y"][i], d["who"][i]) for k in range(len(PULL))]
    return dict(decay=WEIGHT_DECAY[a], epochs=EPOCHS[b], pull_mlp=PULL[pull[0].argmin()], pull_lda=PULL[pull[1].argmin()])

def run_fold(d, held, seed, shuffles=0):
    """Predictions for the held-out people from every model. -1 where a model may not be scored."""
    held = np.asarray(held); sub = np.isin(d["who"], held); train = np.setdiff1d(np.unique(d["who"]), held); s = choose(d, train, seed); out = {}
    def put(name, l, runs=(0, 1, 2)): p = np.full(len(d["y"]), -1); i = sub & np.isin(d["run"], runs); p[i] = l[i] > 0; out[name] = p
    def spread(L): f = np.zeros(len(d["y"])); [f.__setitem__(d["who"] == p, l) for (p, _), l in L.items()]; return f
    first = d["trial"] % 2 == 0; m = eb.fit(d["X"], d["y"], d["who"], 2, ~sub & first); p = np.full(len(d["y"]), -1); p[sub] = eb.predict(m, d["X"][sub]); out["base"] = p
    Z, lda, P = population(d, train, seed, s["decay"], s["epochs"]); P = P[s["epochs"]]; put("align", logits(lda, Z)[0]); put("mlp", logits(P, Z).mean(0))
    put("mlp_pers", spread(tuned_logits(P, Z, d, held, [0], [s["pull_mlp"]])), (1, 2)); put("lda_pers", spread(tuned_logits(lda, Z, d, held, [0], [s["pull_lda"]])), (1, 2)); put("mlp_pers30", spread(tuned_logits(P, Z, d, held, [0, 1], [s["pull_mlp"]])), (2,))
    own = np.full(len(d["y"]), -1)                      # recording 1 only, nothing from other people
    for h in held: i = d["who"] == h; c = i & (d["run"] == 0); t = i & (d["run"] > 0); own[t] = eb.predict(eb.fit(d["X"], d["y"], d["who"], 2, c), d["X"][t])
    out["own"] = own; sh = []; rng = np.random.default_rng([eb.SEED, seed])
    for _ in range(shuffles):
        y = d["y"].copy()
        for h in held: c = np.flatnonzero((d["who"] == h) & (d["run"] == 0)); y[c] = y[rng.permutation(c)]
        q = np.full(len(y), -1); i = sub & (d["run"] > 0); q[i] = spread(tuned_logits(P, Z, d, held, [0], [s["pull_mlp"]], y))[i] > 0; sh.append(q)
    return dict(pred=out, settings=s, shuffled=np.array(sh))

# ---------- running it ----------
def one(p):
    ix = [eb.CHANNELS.index(c) for c in SUB]; g = np.ix_(ix, ix); post, pre, y, broad = [], [], [], 0
    for x, cues, lab in eb.load_person(p):
        x = x - x.mean(0); f = ec.causal(x, ec.BROAD); broad = broad + f @ f.T / f.shape[1]; y += lab
        for w, o in (("post", post), ("pre", pre)): o.append(eb.window_covariances(x, cues, w, eb.BANDS)[..., g[0], g[1]])
    return np.concatenate(post), np.concatenate(pre), y, broad / np.trace(broad)
D = {}
def share(d): D.update(d)
def job(a):
    pipe, k, folds, shuffles = a; layout, kind, window = PIPES[pipe]; held = folds[k]; ids = D["ids"]; g = [eb.CHANNELS.index(c) for c in SUB]
    M = ec.cleaner(dict(broad=D["broad"]), ~np.isin(ids, held), kind) if kind else np.eye(64); names = eb.LAYOUTS[layout]; n = len(names)
    A = (np.eye(n) - 1 / n) @ M[np.ix_([eb.CHANNELS.index(c) for c in names], g)]; X = A @ D[window] @ A.T; X /= np.trace(X, axis1=-2, axis2=-1)[..., None, None]
    return pipe, k, run_fold(dict(X=X, y=D["y"], who=D["who"], run=D["run"], trial=D["trial"]), held, k, shuffles)
def scores(pred, runs):
    i = np.isin(D["run"], runs) & (D["trial"] % 2 == 0) & (pred >= 0); s = {}
    for p in D["ids"]:
        r = [(pred[i & (D["who"] == p) & (D["y"] == c)] == c) for c in (0, 1)]
        if min(map(len, r)): s[p] = dict(balanced=float(np.mean([v.mean() for v in r])), recall=[float(v.mean()) for v in r])
    return s
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def settings():
    return dict(name="personalize_v1", primary="movement-8: mlp_pers minus mlp on runs 8 and 12, first-of-pair; gain only if the whole 95% paired interval is above 0 and removing eye signals costs mlp_pers less than 3 points", prior=PRIOR, hidden=HIDDEN, seeds=SEEDS, lr=LR, weight_decay=WEIGHT_DECAY, epochs=EPOCHS,
        pull=PULL, ft_steps=FT_STEPS, ft_lr=FT_LR, inner=INNER, n_shuffle=N_SHUFFLE, models=MODELS, pipes=PIPES, secondary=SECONDARY, folds=eb.make_folds(), seed=eb.SEED, torch=torch.__version__,
        code_sha256={p: sha(p) for p in ("scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "results/baseline_v1/predictions.csv", "results/eye_check_v1/predictions.csv")})

def main(check=True):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn")  # copying a process that has loaded PyTorch hangs on macOS
    with ctx.Pool(6) as pool: parts = pool.map(one, ids, chunksize=2)
    D.update(ids=ids, post=np.concatenate([p[0] for p in parts]), pre=np.concatenate([p[1] for p in parts]), y=np.concatenate([p[2] for p in parts]), broad=np.stack([p[3] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids)))
    print(f"features {time.time()-t0:.0f}s", flush=True); P = {f"{a}:{m}": np.full(len(D["y"]), -1) for a in PIPES for m in MODELS}; chosen = {a: [None] * len(folds) for a in PIPES}; sh = np.full((N_SHUFFLE, len(D["y"])), -1)
    with ctx.Pool(8, share, (dict(D),)) as pool:
        for pipe, k, r in pool.imap_unordered(job, [(a, k, folds, N_SHUFFLE if a == "motor8" else 0) for a in PIPES for k in range(len(folds))]):
            i = np.isin(D["who"], folds[k]); chosen[pipe][k] = r["settings"]
            for m in MODELS: P[f"{pipe}:{m}"][i] = r["pred"][m][i]
            if len(r["shuffled"]): sh[:, i] = r["shuffled"][:, i]
    print(f"models {time.time()-t0:.0f}s", flush=True); first = D["trial"] % 2 == 0; eye = np.full(len(first), -1); old = list(csv.DictReader(open(ROOT / "results/eye_check_v1/predictions.csv"))); eye[first] = [int(r["eye_only"]) for r in old]
    if check:   # the starting model must be exactly the ones already reported
        for a, c in (("motor8", "motor8"), ("motor8_eyeclean", "motor8_eyeclean"), ("unicorn", "unicorn"), ("unicorn_eyeclean", "unicorn_eyeclean")): assert list(P[f"{a}:base"][first]) == [int(r[c]) for r in old], a
    per = {}; S = {}
    for n, p in P.items():
        for tag, runs in (("later", (1, 2)), ("rec1", (0,)), ("rec3", (2,))):
            s = scores(p, runs)
            if s: b = np.array([v["balanced"] for v in s.values()]); per[f"{n}:{tag}"] = s; S[f"{n}:{tag}"] = dict(balanced=float(b.mean()), ci95=ec.interval(b), recall=np.mean([v["recall"] for v in s.values()], 0).tolist(), people=len(s), people_above_half=int((b > .5).sum()))
    def change(a, b): q = [p for p in per[a] if p in per[b]]; return ec.paired([per[a][p]["balanced"] for p in q], [per[b][p]["balanced"] for p in q])
    tag = lambda m: "rec3" if m == "mlp_pers30" else "later"; ch = {}
    for pipe in PIPES:
        for a, b in [["mlp_pers", "mlp"], *SECONDARY]: ch[f"{pipe}: {a} minus {b}"] = change(f"{pipe}:{a}:{tag(a)}", f"{pipe}:{b}:{tag(a)}")
    for l in ("motor8", "unicorn"):
        for m in MODELS: ch[f"{l} eyes removed: {m}"] = change(f"{l}_eyeclean:{m}:{tag(m)}", f"{l}:{m}:{tag(m)}")
    later = first & (D["run"] > 0); agree = {}
    for l in ("motor8", "unicorn"):
        for m in MODELS: i = later & (P[f"{l}:{m}"] >= 0); v = list(ec.agreement(P[f"{l}:{m}"][i], eye[i], D["y"][i], D["who"][i]).values()); agree[f"{l}:{m}"] = dict(mean=float(np.mean(v)), ci95=ec.interval(v), people=len(v))
    g = ch["motor8: mlp_pers minus mlp"]; e = ch["motor8 eyes removed: mlp_pers"]; null = [float(np.mean([v["balanced"] for v in scores(q, (1, 2)).values()])) for q in sh]; obs = S["motor8:mlp_pers:later"]["balanced"]
    raw = []
    for a, b in SECONDARY: x, z = per[f"motor8:{a}:{tag(a)}"], per[f"motor8:{b}:{tag(a)}"]; raw.append(float(wilcoxon([x[p]["balanced"] - z[p]["balanced"] for p in x], alternative="greater").pvalue))
    adj, hi = [0] * len(raw), 0
    for r, i in enumerate(np.argsort(raw)): hi = max(hi, min(1, raw[i] * (len(raw) - r))); adj[i] = hi
    out = dict(models=S, changes=ch, primary=dict(gain=g, eyes_removed=e, passes_eye_check=e["change"] > -LIMIT, counts_as_gain=g["ci95"][0] > 0 and e["change"] > -LIMIT), shuffled_calibration=dict(mean=float(np.mean(null)), max=max(null), observed=obs, p=(1 + sum(v >= obs for v in null)) / (N_SHUFFLE + 1)),
        agreement=agree, secondary=[dict(a=a, b=b, p=p, p_holm=q) for (a, b), p, q in zip(SECONDARY, raw, adj)], chosen=chosen, provenance=dict(config_sha256=sha("configs/personalize_v1.json"), seconds=round(time.time() - t0)))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump(per, open(OUT / "per_person.json", "w")); json.dump(null, open(OUT / "shuffled_calibration.json", "w"))
    with open(OUT / "predictions.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "trial", "label", *P]); w.writerows([D["who"][i], eb.RUNS[D["run"][i]], D["trial"][i] + 1, D["y"][i], *(int(q[i]) for q in P.values())] for i in range(len(first)))
    print(f"done {time.time()-t0:.0f}s")

if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/personalize_v1.json"))
    else: main()
