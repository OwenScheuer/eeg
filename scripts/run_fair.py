"""Fair tests of OpenBMI and PhysioNet (docs/OPENBMI_FAIR_PLAN.md). Development people only. No OpenBMI recording is scored by a model trained on its own left/right order.
Usage: run_fair.py features | --lock | run      Five low-priority workers (the research lead allowed more cores on 2026-12-29)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, json, multiprocessing as mp, sys, time
import numpy as np
import run_openbmi as ro, eeg_baseline as eb, eye_check as ec, personalize as pz

ROOT = eb.ROOT; CFG, OUT = ROOT / "configs/fair_v1.json", ROOT / "results/fair_v1"; FEATURES = OUT / "features"
ro.WORKERS = 5
N_ORDERS, P_MAX, EYE_COST, AGREE = 1000, .05, .03, (.3, .7)
MAIN = ("move", "move_eyeclean", "move_backclean", "move_precue"); ALONE = ("eye", "muscle")

# ---------- orders ----------
def orders(d):
    """For every trial: which left/right order its recording followed. 0 is the most common."""
    key = np.char.add(d["who"].astype(str), np.char.add("|", d["sitting"].astype(str))); seq = {k: "".join(map(str, d["y"][key == k])) for k in np.unique(key)}
    n = {}; [n.__setitem__(s, n.get(s, 0) + 1) for s in seq.values()]; rank = {s: i for i, s in enumerate(sorted(n, key=lambda s: (-n[s], s)))}
    return np.array([rank[seq[k]] for k in key])
def order_table(d):
    """One row of labels per order, by trial number."""
    o = orders(d); T = np.stack([d["y"][o == k][:int(d["trial"].max()) + 1] for k in range(o.max() + 1)]); return o, T
def check_distinct(T):
    a = [float((T[i] == T[j]).mean()) for i in range(len(T)) for j in range(i)]; assert not a or (min(a) >= AGREE[0] and max(a) <= AGREE[1]), f"two orders are nearly alike: {min(a)}, {max(a)}"; return [min(a), max(a)] if a else None
def separated(d, o, held, k):
    """Test and training trials for one group of held-out people and one order."""
    test = np.isin(d["who"], held) & (o == k); train = ~np.isin(d["who"], held) & (o != k) & d["use"]
    assert not set(o[test]) & set(o[train]) and not set(d["who"][test]) & set(d["who"][train]); return test, train

# ---------- models ----------
def predict_alone(d, o, held, pipe):
    """Test 3: OpenBMI only, other people and other orders."""
    out = np.full(len(d["y"]), -1)
    for k in np.unique(o[np.isin(d["who"], held)]):
        test, train = separated(d, o, held, k)
        if pipe in ALONE: out[test] = ec.cv_lda(d[pipe][test | train], d["y"][test | train], d["who"][test | train], [held])[test[test | train]]; continue
        X = ro.inputs(d, pipe, ro.cleaner(d, np.unique(d["who"][train]), ro.PIPES[pipe][1])); X = ro.align(X, d, X[train].mean(0)); out[test] = eb.predict(eb.fit(X, d["y"], d["who"], 2, train), X[test])
    return out
DATA = {}
def share(D, o): os.nice(10); DATA.update(D, orders=o)
def job(a):
    t, pipe, how, k = a; held = ro.folds_of(t)[k]
    if how == "alone": p = predict_alone(DATA[t], DATA["orders"], held, pipe); return a, p >= 0, p[p >= 0]
    return a, *ro.predict_fold(DATA, t, held, pipe, how)
def run(D, jobs):
    P = {}
    with mp.get_context("spawn").Pool(ro.WORKERS, share, (D, orders(D["openbmi"]))) as pool:
        for (t, pipe, how, _), test, p in pool.imap_unordered(job, [(*j, k) for j in jobs for k in range(eb.N_FOLDS)]): P.setdefault(f"{t}|{pipe}|{how}", np.full(len(test), -1))[test] = p
    assert all((p >= 0).all() for p in P.values()); return P

# ---------- scores ----------
def balanced(Y, p, who):
    """Mean over people of balanced accuracy, for many label sets at once. Y: sets x trials."""
    r = np.zeros(len(Y)); ids = np.unique(who)
    for w in ids:
        i = who == w; hit = Y[:, i] == p[i]
        for c in (0, 1): m = Y[:, i] == c; r += (hit & m).sum(1) / m.sum(1) / 2
    return r / len(ids)
def made_up(d, o, p, mask, n=N_ORDERS):
    """How often a made-up order scores as well. Recordings sharing an order share the made-up one."""
    r = np.random.default_rng(eb.SEED); K, L = int(o.max()) + 1, int(d["trial"].max()) + 1; base = np.arange(L) % 2
    F = np.array([[r.permutation(base) for _ in range(K)] for _ in range(n)]); null = balanced(F[:, o[mask], d["trial"][mask]], p[mask], d["who"][mask]); real = float(balanced(d["y"][mask][None], p[mask], d["who"][mask])[0])
    return dict(score=real, p=float((1 + (null >= real - 1e-12).sum()) / (n + 1)), made_up_mean=float(null.mean()), made_up_95=float(np.percentile(null, 95)))
def results(D, P):
    d, o = D["openbmi"], orders(D["openbmi"]); per = {k: ro.people_scores(D[k.split("|")[0]], p) for k, p in P.items()}; T = {k: ro.table(v) for k, v in per.items()}
    parts = dict(all=d["score"], common=d["score"] & (o == 0), others=d["score"] & (o > 0)); O = {k: {n: made_up(d, o, p, m) | dict(people=len(np.unique(d["who"][m])), recall=ro.table(ro.people_scores(d, p, m))["recall"]) for n, m in parts.items()} for k, p in P.items() if k.startswith("openbmi")}
    f = lambda t, a, h: per[f"{t}|{a}|{h}"]; C = {f"physionet|{a}|both minus same": ro.change(f("physionet", a, "both"), f("physionet", a, "same")) for a in MAIN}
    for t, h in (("physionet", "same"), ("physionet", "both"), ("openbmi", "transfer"), ("openbmi", "alone")): C |= {f"{t}|{h}|{a} minus move": ro.change(f(t, a, h), f(t, "move", h)) for a in ("move_eyeclean", "move_backclean")}
    eye = lambda t, h: C[f"{t}|{h}|move_eyeclean minus move"]["change"] > -EYE_COST
    one = dict(gain_above_zero=C["physionet|move|both minus same"]["wide"][0] > 0, survives_eye_removal=eye("physionet", "both"), precue_clean=T["physionet|move_precue|both"]["wide"][0] <= .5)
    two = dict(beats_made_up_orders=O["openbmi|move|transfer"]["all"]["p"] <= P_MAX, survives_eye_removal=eye("openbmi", "transfer"), precue_clean=O["openbmi|move_precue|transfer"]["all"]["p"] > P_MAX)
    return dict(tables=T, openbmi=O, changes=C, test1=one | dict(passed=all(one.values())), test2=two | dict(passed=all(two.values()))), per
def everything(D, check=True):
    o, T = order_table(D["openbmi"]); near = check_distinct(T); P = run(D, [("physionet", a, "same") for a in MAIN])
    if check:
        old = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); d = D["physionet"]; assert [r["person"] for r in old] == list(d["who"]) and [int(r["label"]) for r in old] == list(d["y"])
        for a, b in (("move", "motor8:align"), ("move_eyeclean", "motor8_eyeclean:align"), ("move_precue", "motor8_precue:align")): assert [int(r[b]) for r in old] == list(P[f"physionet|{a}|same"]), f"{a} does not reproduce our earlier result"
        print("earlier PhysioNet predictions reproduced exactly", flush=True)
    P |= run(D, [("physionet", a, "both") for a in MAIN] + [("openbmi", a, "transfer") for a in MAIN] + [("openbmi", a, "alone") for a in (*MAIN, *ALONE)]); out, per = results(D, P); out["orders"] = dict(sizes=np.bincount(o[D["openbmi"]["trial"] == 0]).tolist(), agreement=near); return out, P, per

# ---------- running ----------
def make(a):
    s, p = a; f = FEATURES / s / f"{p}.npz"
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f"part_{p}.npz"); np.savez(t, **dict(openbmi=ro.person_openbmi, physionet=ro.person_physionet)[s](p)); t.rename(f)
def load(s, m): ids = m.SPLIT["development"]; return ro.gather(s, [dict(np.load(FEATURES / s / f"{p}.npz")) for p in ids], ids)
CODE = ["scripts/run_fair.py", "scripts/run_openbmi.py", "docs/OPENBMI_FAIR_PLAN.md"] + [c for c in ro.CODE if c not in ("scripts/run_openbmi.py", "docs/OPENBMI_PLAN.md")]
def settings(): return json.loads(json.dumps(dict(name="fair_v1", plan="docs/OPENBMI_FAIR_PLAN.md", layouts=ro.LAY, pairs=ro.PAIRS, pipes={k: ro.PIPES[k] for k in MAIN}, muscle_bands=ro.MUSCLE_BANDS, warmup=ro.WARMUP, prior=pz.PRIOR, widen=ro.WIDEN, made_up_orders=N_ORDERS, p_max=P_MAX, eye_cost=EYE_COST, order_agreement=AGREE, seed=eb.SEED, folds={s: ro.folds_of(s) for s in ro.SETS}, code_sha256={p: ro.sha(p) for p in CODE})))
if __name__ == "__main__":
    os.nice(10); what = sys.argv[1]; t0 = time.time()
    if what == "features":
        with mp.get_context("spawn").Pool(ro.WORKERS) as pool:
            for i, _ in enumerate(pool.imap_unordered(make, [(s, p) for s, m in (("openbmi", ro.ob), ("physionet", eb)) for p in m.SPLIT["development"]]), 1): i % 20 == 0 and print(i, f"{time.time()-t0:.0f}s", flush=True)
    elif what == "--lock": assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", ro.sha("configs/fair_v1.json"))
    elif what == "run":
        assert json.loads(CFG.read_text()) == settings(), "code or settings differ from the locked config"; assert not (OUT / "summary.json").exists(), "already run once"
        D = dict(openbmi=load("openbmi", ro.ob), physionet=load("physionet", eb)); out, P, per = everything(D); out["provenance"] = dict(config_sha256=ro.sha("configs/fair_v1.json"), seconds=round(time.time() - t0))
        np.savez_compressed(OUT / "predictions.npz", **{k.replace("|", "__"): v for k, v in P.items()}, **{f"{s}__{k}": d[k] for s, d in D.items() for k in ("who", "y", "sitting", "trial", "score")}); json.dump(per, open(OUT / "per_person.json", "w")); json.dump(out, open(OUT / "summary.json", "w"), indent=1); print(f"done {time.time()-t0:.0f}s")
    else: sys.exit(__doc__)
