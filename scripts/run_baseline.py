"""Run the locked baseline (configs/baseline_v1.json) once on the development people.
  --lock  write the config: settings, folds, planned tests, code hashes. Refuses to overwrite.
  (none)  verify hashes, run everything, write results/baseline_v1/. Refuses to overwrite results.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, json, multiprocessing as mp, pathlib, sys, tempfile, time
import numpy as np
from scipy.stats import norm, wilcoxon
import eeg_baseline as eb

ROOT = eb.ROOT; CFG = ROOT / "configs/baseline_v1.json"; OUT = ROOT / "results/baseline_v1"; N_PERM, N_BOOT = 200, 10_000
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
CODE = ["scripts/eeg_baseline.py", "scripts/run_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json"]
LAY = list(eb.LAYOUTS)
# name: (task, window, bands, layout, trained on)
ANALYSES = {f"lr_{l}": ("lr", "post", "main", l, "first") for l in LAY}
ANALYSES |= {f"lr_alltrials_{l}": ("lr", "post", "main", l, "all") for l in LAY}
ANALYSES |= {f"precue_{l}": ("lr", "pre", "main", l, "first") for l in LAY}
ANALYSES |= {f"precue_alltrials_{l}": ("lr", "pre", "main", l, "all") for l in LAY}
ANALYSES |= {f"lowfreq_{l}": ("lr", "post", "eye", l, "first") for l in ("all64", "front8")}
ANALYSES |= {f"rest_{l}": ("rest", "both", "main", l, "first") for l in LAY}
ANALYSES |= {f"three_{l}": ("three", "both", "main", l, "first") for l in LAY}
# Secondary tests, one-sided, Holm-corrected together. (a, b): a beats b.
#   b is a number: 200 full reruns with shuffled labels; p from a normal curve fitted to them, because counting alone cannot go below 1/201.
#   b is an analysis: paired Wilcoxon across people. People in one fold share a model, so these p-values are approximate.
SECONDARY = [["lr_unicorn", .5], ["lr_motor8", .5], ["lr_front8", .5], ["lr_back8", .5], ["lr_motor8", "lr_front8"], ["lr_motor8", "lr_back8"],
             ["precue_all64", .5], ["precue_motor8", .5], ["precue_alltrials_all64:second", .5], ["lowfreq_all64", .5], ["lowfreq_front8", .5],
             ["lr_alltrials_all64:first", .5], ["lr_alltrials_all64:second", .5],
             ["rest_all64", .5], ["rest_motor8", .5], ["rest_motor8", "rest_front8"], ["rest_motor8", "rest_back8"], ["three_all64", 1/3]]

def settings():
    return dict(name="baseline_v1", primary="lr_all64 balanced accuracy > 0.5, 200 within-person label shuffles", seed=eb.SEED, fs=eb.FS, runs=eb.RUNS, bands=eb.BANDS,
        eye_bands=eb.EYE_BANDS, filter=f"butter({eb.FILTER_ORDER}, band) causal single pass", windows_samples=eb.WINDOWS, csp_filters_per_side=eb.FILTERS_PER_SIDE,
        lda="Ledoit-Wolf shrinkage, equal priors", layouts=eb.LAYOUTS, analyses=ANALYSES, secondary=SECONDARY, secondary_method="vs chance: normal approximation to 200 label-shuffled reruns; paired: Wilcoxon (approximate)", n_perm=N_PERM, n_boot=N_BOOT, folds=eb.make_folds(), code_sha256={p: sha(p) for p in CODE})

def extract(person):
    rows, post, pre, eye = [], [], [], []
    for run, (x, cues, lab) in zip(eb.RUNS, eb.load_person(person)):
        post.append(eb.window_covariances(x, cues, "post", eb.BANDS)); pre.append(eb.window_covariances(x, cues, "pre", eb.BANDS)); eye.append(eb.window_covariances(x, cues, "post", eb.EYE_BANDS))
        rows += [(person, run, i + 1, l) for i, l in enumerate(lab)]
    return rows, np.concatenate(post), np.concatenate(pre), np.concatenate(eye)

def permute(a):
    """One label-shuffled rerun. Returns the mean balanced accuracy for each scored part."""
    path, y, who, first, folds, k, trained, seed = a; X = np.load(path, mmap_mode="r"); rng = np.random.default_rng([eb.SEED, seed])
    y = eb.shuffle_pairs(y, who, first, rng) if trained == "all" else eb.shuffle_within(y, who, rng); p = eb.cross_validate(X, y, who, folds, k)
    score = lambda q: float(np.mean([v["balanced"] for v in eb.person_scores(y, q, who, k).values()]))
    return {"": score(p)} if trained == "first" else {":first": score(np.where(first, p, -1)), ":second": score(np.where(first, -1, p))}

def main():
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds = cfg["folds"]
    with mp.Pool(6) as pool: parts = pool.map(extract, eb.SPLIT["development"], chunksize=2)
    rows = [r for p in parts for r in p[0]]; post, pre, eye = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3)); del parts
    who = np.array([r[0] for r in rows]); trial = np.array([r[2] for r in rows]); y = np.array([r[3] for r in rows]); first = trial % 2 == 1
    assert len(rows) == 83 * 45 and first.sum() == 1992 and y[first].sum() == 990
    print(f"features ready {time.time()-t0:.0f}s", flush=True); summary, scores, preds, null = {}, {}, {}, {}
    tested = {a.split(":")[0] for a, b in SECONDARY if not isinstance(b, str)} | {"lr_all64"}; tmp = tempfile.TemporaryDirectory(); pool = mp.Pool(8)
    def shuffles(name, X, yy, ww, ff, k, trained):
        if name not in tested: return
        f = pathlib.Path(tmp.name) / "x.npy"; np.save(f, X); R = pool.map(permute, [(str(f), yy, ww, ff, folds, k, trained, s) for s in range(N_PERM)], chunksize=5)
        for part in R[0]: null[name + part] = [r[part] for r in R]
    def record(name, yy, pred, ww, k):
        s = eb.person_scores(yy, pred, ww, k); scores[name] = s; b = np.array([v["balanced"] for v in s.values()]); rng = np.random.default_rng(eb.SEED)
        boot = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1); ok = pred >= 0
        summary[name] = dict(people=len(b), balanced=float(b.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(), sd=float(b.std(ddof=1)), people_above_chance_level=int((b > 1/k).sum()),
            recall=np.mean([v["recall"] for v in s.values()], 0).tolist(), confusion=[[int(((yy == a) & (pred == c) & ok).sum()) for c in range(k)] for a in range(k)])
    for name, (task, window, bands, layout, trained) in ANALYSES.items():
        if task == "lr":
            X = eb.to_layout(eye if bands == "eye" else pre if window == "pre" else post, layout); tr = first if trained == "first" else None
            p = eb.cross_validate(X, y, who, folds, 2, train=tr, test=tr); preds[name] = p
            if trained == "first": record(name, y, p, who, 2); shuffles(name, X[first], y[first], who[first], None, 2, "first")
            else:
                for part, m in (("first", first), ("second", ~first)): record(f"{name}:{part}", y, np.where(m, p, -1), who, 2)
                shuffles(name, X, y, who, first, 2, "all")
        else:
            X = eb.to_layout(np.concatenate([post[first], pre[first]]), layout); n = first.sum(); ww = np.concatenate([who[first]] * 2)
            yy = np.concatenate([np.ones(n, int), np.zeros(n, int)]) if task == "rest" else np.concatenate([y[first], np.full(n, 2)]); k = 2 if task == "rest" else 3
            p = eb.cross_validate(X, yy, ww, folds, k); record(name, yy, p, ww, k); shuffles(name, X, yy, ww, None, k, "first")
            for tag, part in (("imagery", p[:n]), ("rest", p[n:])): z = np.full(len(y), -1); z[first] = part; preds[f"{name}:{tag}"] = z
        print(name, f"{time.time()-t0:.0f}s", flush=True)
    keep = who != "S024"; X = eb.to_layout(post, "all64"); record("lr_all64_without_S024", y[keep], eb.cross_validate(X[keep], y[keep], who[keep], folds, 2, first[keep], first[keep]), who[keep], 2)
    opp = np.array([-1 if t == 1 else 1 - y[i - 1] for i, t in enumerate(trial)])
    summary["guess_opposite"] = {k: float((opp[m] == y[m]).mean()) for k, m in (("trials_2_to_15", trial > 1), ("first_of_pair_3_to_15", first & (trial > 1)), ("second_of_pair", ~first))}
    pool.close(); tmp.cleanup(); n0 = null["lr_all64"]
    obs = summary["lr_all64"]["balanced"]; summary["primary_test"] = dict(observed=obs, null_mean=float(np.mean(n0)), null_sd=float(np.std(n0, ddof=1)), null_max=float(max(n0)), p=(1 + sum(v >= obs for v in n0)) / (N_PERM + 1))
    val = lambda n: np.array([v["balanced"] for v in scores[n].values()]) if isinstance(n, str) else n
    pv = lambda a, b: wilcoxon(val(a) - val(b), alternative="greater").pvalue if isinstance(b, str) else norm.sf((val(a).mean() - np.mean(null[a])) / np.std(null[a], ddof=1))
    raw = [float(pv(a, b)) for a, b in SECONDARY]; adj, hi = [0] * len(raw), 0
    for r, i in enumerate(np.argsort(raw)): hi = max(hi, min(1, raw[i] * (len(raw) - r))); adj[i] = hi
    summary["secondary_tests"] = [dict(a=a, b=b, mean_difference=float(np.mean(val(a) - val(b))), p=p, p_holm=q) for (a, b), p, q in zip(SECONDARY, raw, adj)]
    summary["provenance"] = dict(config_sha256=sha("configs/baseline_v1.json"), code_sha256=cfg["code_sha256"], dataset="eegmmidb v1.0.0", numpy=np.__version__, seconds=round(time.time() - t0))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1); json.dump(scores, open(OUT / "per_person.json", "w")); json.dump(null, open(OUT / "permutation_null.json", "w"))
    with open(OUT / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["person", "run", "trial", "label", *preds]); w.writerows([*r, *(int(p[i]) for p in preds.values())] for i, r in enumerate(rows))
    print(f"done {time.time()-t0:.0f}s")

if __name__ == "__main__":
    if "--lock" in sys.argv:
        assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/baseline_v1.json"))
    else: main()
