"""How much calibration does a new person need? (docs/CALIBRATION_PLAN.md). Development people only.
Calibration: the last n left/right pairs before recording 3 (run 12). Scored: recording 3, first-of-pair trials only.
free = alignment only, no labels. label = same alignment plus tuning LDA on the labels. *_live = alignment also keeps updating during recording 3."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, sys, time
import numpy as np, torch
from scipy.stats import wilcoxon
import eeg_baseline as eb, eye_check as ec, personalize as pz
torch.set_num_threads(1)

ROOT = eb.ROOT; CFG = ROOT / "configs/calibration_v1.json"; OUT = ROOT / "results/calibration_v1"
AMOUNTS = [0, 2, 4, 7, 14]                    # left/right pairs; one pair lasts about 16 seconds
PULL = pz.PULL                                # pull toward the population weights, chosen per amount inside the training people
INNER, N_SHUFFLE, LIMIT, MAIN = 3, 200, .03, "motor8"
SECONDARY = [["free:14", "free:0"], ["label:14", "label:0"], ["label:14", "label:7"]]   # Holm, one-sided paired Wilcoxon (approximate), movement-8

# ---------- calibration ----------
def pairs(d, p, n):
    """Trial numbers of the last n complete pairs before recording 3, oldest first. Trial 15 of a recording has no partner and is never used."""
    i = np.flatnonzero((d["who"] == p) & (d["run"] < 2) & (d["trial"] < 14)); assert len(i) == 28 and (np.diff(d["run"][i] * 15 + d["trial"][i]) > 0).all(); return i[28 - 2 * n:]
def whiten(X, R):
    v, U = np.linalg.eigh(R); keep = v > v[..., -1:] * 1e-8; W = (U * np.where(keep, 1 / np.sqrt(np.where(keep, v, 1)), 0)[..., None, :]) @ np.swapaxes(U, -1, -2); X = W @ X @ W; return (X + np.swapaxes(X, -1, -2)) / 2
def population(d, train):
    """The standard aligned LDA, fitted on first-of-pair trials of the people in `train`. Returns their average covariance, the feature step and the LDA weights."""
    k = np.isin(d["who"], train); e = {q: d[q][k] for q in ("X", "y", "who", "run", "trial")}; pop = e["X"].mean(0); m = eb.fit(pz.align(e, pop), e["y"], e["who"], 2, e["trial"] % 2 == 0)
    return pop, m, [pz.T(m["coef"][1] - m["coef"][0])[None], pz.T([m["bias"][1] - m["bias"][0]])]
def person(d, p, n, pop, m):
    """Features of the calibration trials and of recording 3, the latter with frozen and with live alignment."""
    c = pairs(d, p, n); t = np.flatnonzero((d["who"] == p) & (d["run"] == 2)); assert (d["trial"][t] == np.arange(15)).all(); total = pz.PRIOR * pop + d["X"][c].sum(0); frozen = total / (pz.PRIOR + 2 * n)
    seen = np.concatenate([np.zeros((1, *pop.shape)), np.cumsum(d["X"][t], 0)]); j = np.arange(15) - np.arange(15) % 2; live = (total + seen[j]) / (pz.PRIOR + 2 * n + j)[:, None, None, None]
    f = lambda i, R: (eb.features(whiten(d["X"][i], R), m["F"]) - m["mu"]) / m["sd"] if len(i) else np.empty((0, len(m["mu"]))); return dict(c=c, t=t, cal=f(c, frozen), frozen=f(t, frozen), live=f(t, live))
def tune(lda, B, y, pulls):
    """One LDA per person and pull, started from the population's. B: results of person(). Returns weights ordered person x pull."""
    k = len(pulls); rep = lambda a: pz.T(np.repeat(np.stack(a), k, 0)); return pz.fine_tune([q.repeat(len(B) * k, *[1] * (q.ndim - 1)) for q in lda], rep([b["cal"] for b in B]), rep([y[b["c"]] for b in B]), rep([pz.cal_weights(y[b["c"]]) for b in B]), pz.T(np.tile(pulls, len(B))))
def run_logits(P, Z):
    with torch.no_grad(): return pz.net(P, pz.T(Z)).numpy()

def choose(d, train):
    """Pull strength per amount, using training people only: some play the part of new people and are scored on their recording 3."""
    g = np.zeros((len(AMOUNTS), len(PULL)))
    for k in range(INNER):
        new = train[k::INNER]; pop, m, lda = population(d, np.setdiff1d(train, new))
        for a, n in enumerate(AMOUNTS):
            if not n: continue
            B = [person(d, p, n, pop, m) for p in new]; L = run_logits(tune(lda, B, d["y"], PULL), np.repeat(np.stack([b["frozen"] for b in B]), len(PULL), 0)).reshape(len(B), len(PULL), 15)[..., ::2]; t = np.concatenate([b["t"][::2] for b in B])
            g[a] += [pz.score_loss(L[:, q].ravel(), d["y"][t], d["who"][t]) for q in range(len(PULL))]
    return {n: PULL[g[a].argmin()] for a, n in enumerate(AMOUNTS) if n}, g

def run_fold(d, held, pulls=None, shuffles=0, seed=0):
    """Evidence (right minus left) and guesses for the held-out people's recording 3. NaN and -1 elsewhere."""
    train = np.setdiff1d(np.unique(d["who"]), held); pulls = pulls or choose(d, train)[0]; pop, m, lda = population(d, train); logit = {}; sh = {}; rng = np.random.default_rng([eb.SEED, seed]); N = len(d["y"])
    def put(B, P, z): l = np.full(N, np.nan); l[np.concatenate([b["t"] for b in B])] = run_logits(P, np.stack([b[z] for b in B])).ravel(); return l
    for n in AMOUNTS:
        B = [person(d, p, n, pop, m) for p in held]; start = [q.repeat(len(B), *[1] * (q.ndim - 1)) for q in lda]; P = tune(lda, B, d["y"], [pulls[n]]) if n else start
        for name, q in (("free", start), ("label", P)): logit[f"{name}:{n}"] = put(B, q, "frozen"); logit[f"{name}_live:{n}"] = put(B, q, "live")
        if n and shuffles:
            sh[n] = []
            for _ in range(shuffles):
                y = d["y"].copy()
                for b in B: y[b["c"]] = y[rng.permutation(b["c"])]
                sh[n].append(guess(put(B, tune(lda, B, y, [pulls[n]]), "frozen")))
    return dict(logit=logit, pred={k: guess(l) for k, l in logit.items()}, pulls=pulls, scrambled=sh)
guess = lambda l: np.where(np.isnan(l), -1, l > 0).astype(int)

def decide(gain, eyes_removed, gain_without_eyes):
    ok = dict(interval_above_zero=gain["ci95"][0] > 0, passes_eye_check=eyes_removed["change"] > -LIMIT, leads_without_eyes=gain_without_eyes["change"] > 0); return dict(gain=gain, eyes_removed=eyes_removed, gain_without_eyes=gain_without_eyes, **ok, labels_worth_it=all(ok.values()))

# ---------- running it ----------
def data(pipe, held):
    layout, kind, window = pz.PIPES[pipe]; D = pz.D; names = eb.LAYOUTS[layout]; n = len(names); M = ec.cleaner(dict(broad=D["broad"]), ~np.isin(D["ids"], held), kind) if kind else np.eye(64)
    A = (np.eye(n) - 1 / n) @ M[np.ix_([eb.CHANNELS.index(c) for c in names], [eb.CHANNELS.index(c) for c in pz.SUB])]; X = A @ D[window] @ A.T; X /= np.trace(X, axis1=-2, axis2=-1)[..., None, None]; return dict(X=X, **{k: D[k] for k in ("y", "who", "run", "trial")})
def work(a):
    kind, pipe, k, folds, pulls = a; held = np.array(folds[k])
    if kind == "old": return pipe, k, pz.job((pipe, k, folds, 0))[2]["pred"]
    r = run_fold(data(pipe, held), held, pulls, N_SHUFFLE if pipe == MAIN else 0, k); return pipe, k, r
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def settings():
    return dict(name="calibration_v1", primary="movement-8, run 12, first-of-pair: label:14 minus free:14; labels are worth it only if the whole 95% paired interval is above 0, removing eye signals costs label:14 less than 3 points, and with eye signals removed from both it still leads on average",
        amounts_pairs=AMOUNTS, prior=pz.PRIOR, pull=PULL, ft_steps=pz.FT_STEPS, ft_lr=pz.FT_LR, inner=INNER, n_shuffle=N_SHUFFLE, settings_from="pull chosen per fold and amount on movement-8, reused by every control", pipes=pz.PIPES, secondary=SECONDARY, folds=eb.make_folds(), seed=eb.SEED, torch=torch.__version__,
        code_sha256={p: sha(p) for p in ("scripts/run_calibration.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "results/personalize_v1/predictions.csv", "results/eye_check_v1/predictions.csv")})

def main(check=True, load=pz.one, workers=8):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn"); K = range(len(folds)); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True)
    with ctx.Pool(6) as pool: parts = pool.map(load, ids, chunksize=2)
    D = pz.D; D.update(ids=ids, post=np.concatenate([p[0] for p in parts]), pre=np.concatenate([p[1] for p in parts]), y=np.concatenate([p[2] for p in parts]), broad=np.stack([p[3] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids))); n = len(D["y"]); P = {}; sh = {}; say("features")
    with ctx.Pool(workers, pz.share, (dict(D),)) as pool:
        if check:
            old = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); q = {}
            for pipe, k, r in pool.imap_unordered(work, [("old", a, k, folds, None) for a in (MAIN, "motor8_eyeclean", "unicorn") for k in K]):
                for m in ("align", "lda_pers"): q.setdefault(f"{pipe}:{m}", np.full(n, -1))[np.isin(D["who"], folds[k])] = r[m][np.isin(D["who"], folds[k])]
            assert all([int(r[c]) for r in old] == list(p) for c, p in q.items()), "earlier LDA results are not reproduced"; say("earlier LDA reproduced")
        chosen = [None] * len(folds)
        def collect(jobs):
            for pipe, k, r in pool.imap_unordered(work, jobs):
                i = np.isin(D["who"], folds[k])
                for m, p in r["pred"].items(): P.setdefault(f"{pipe}:{m}", np.full(n, -1))[i] = p[i]
                for a, v in r["scrambled"].items(): sh.setdefault(a, np.full((N_SHUFFLE, n), -1))[:, i] = np.array(v)[:, i]
                if pipe == MAIN: chosen[k] = r["pulls"]
        collect([("new", MAIN, k, folds, None) for k in K]); say("main"); collect([("new", a, k, folds, chosen[k]) for a in pz.PIPES if a != MAIN for k in K]); say("controls")
    P = {f"{a}:{m}:{q}": P[f"{a}:{m}:{q}"] for a in pz.PIPES for m in ("free", "label", "free_live", "label_live") for q in AMOUNTS}; keep = np.flatnonzero(D["run"] == 2)
    with open(OUT / "predictions.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "trial", "label", *P]); w.writerows([D["who"][i], eb.RUNS[2], D["trial"][i] + 1, D["y"][i], *(int(q[i]) for q in P.values())] for i in keep)
    per = {c: pz.scores(p, (2,)) for c, p in P.items()}; B = {c: np.array([v["balanced"] for v in s.values()]) for c, s in per.items()}
    R = {c: dict(balanced=float(b.mean()), ci95=ec.interval(b), recall=np.mean([v["recall"] for v in per[c].values()], 0).tolist(), people=len(b), people_above_half=int((b > .5).sum())) for c, b in B.items()}; ch = {}; diff = lambda a, b: ch.setdefault(f"{a} minus {b}", ec.paired(B[a], B[b])); last = AMOUNTS[-1]
    for a in pz.PIPES:
        for q in AMOUNTS[1:]:
            diff(f"{a}:label:{q}", f"{a}:free:{q}")
            for m in ("free", "label"): diff(f"{a}:{m}:{q}", f"{a}:{m}:0"); q != last and diff(f"{a}:{m}:{last}", f"{a}:{m}:{q}")
        for q in AMOUNTS:
            for m in ("free", "label"): diff(f"{a}:{m}_live:{q}", f"{a}:{m}:{q}")
    for l in ("motor8", "unicorn"):
        for q in AMOUNTS:
            for m in ("free", "label"): diff(f"{l}_eyeclean:{m}:{q}", f"{l}:{m}:{q}")
    first = D["trial"] % 2 == 0; eye = np.full(n, -1); eye[first] = [int(r["eye_only"]) for r in csv.DictReader(open(ROOT / "results/eye_check_v1/predictions.csv"))]; i = first & (D["run"] == 2); agree = {}
    for l in ("motor8", "unicorn"):
        for m in ("free", "label"):
            for q in AMOUNTS: v = list(ec.agreement(P[f"{l}:{m}:{q}"][i], eye[i], D["y"][i], D["who"][i]).values()); agree[f"{l}:{m}:{q}"] = dict(mean=float(np.mean(v)), ci95=ec.interval(v), people=len(v))
    raw = [float(wilcoxon(B[f"{MAIN}:{a}"] - B[f"{MAIN}:{b}"], alternative="greater").pvalue) for a, b in SECONDARY]; adj, hi = [0] * len(raw), 0
    for r, j in enumerate(np.argsort(raw)): hi = max(hi, min(1, raw[j] * (len(raw) - r))); adj[j] = hi
    null = {q: [float(np.mean([v["balanced"] for v in pz.scores(x, (2,)).values()])) for x in s] for q, s in sorted(sh.items())}; obs = {q: R[f"{MAIN}:label:{q}"]["balanced"] for q in null}
    out = dict(models=R, changes=ch, primary=decide(ch[f"{MAIN}:label:14 minus {MAIN}:free:14"], ch[f"motor8_eyeclean:label:14 minus {MAIN}:label:14"], ch["motor8_eyeclean:label:14 minus motor8_eyeclean:free:14"]), secondary=[dict(a=a, b=b, p=p, p_holm=q) for (a, b), p, q in zip(SECONDARY, raw, adj)],
        scrambled={q: dict(mean=float(np.mean(v)), min=min(v), max=max(v), observed=obs[q], p=(1 + sum(x >= obs[q] for x in v)) / (N_SHUFFLE + 1)) for q, v in null.items()}, agreement=agree, pulls=chosen, provenance=dict(config_sha256=sha(CFG.relative_to(ROOT)) if check else "rehearsal", seconds=round(time.time() - t0)))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump(per, open(OUT / "per_person.json", "w")); json.dump(null, open(OUT / "scrambled.json", "w")); say("done"); return out

if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/calibration_v1.json"))
    else: main()
