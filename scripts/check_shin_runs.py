"""Copies, runs that may belong to someone else, electrode order and usable trials in Shin2022. Reads the audit's label-free numbers only.
Writes results/shin_audit/runs.json."""
import collections, itertools, json, warnings
import numpy as np
import shin as sh
OUT = sh.ROOT / "results/shin_audit"; CH = sh.CHANNELS; IU = np.triu_indices(16, 1); ODD_DAY = "2022-02-09"
def order_fit(R, D):
    """How well channel similarity follows electrode distance, for the assumed names and every other arrangement of the unconfirmed ones."""
    free = [i for i, c in enumerate(CH) if c not in sh.CONFIRMED]; C = (np.median([r["band_corr"] for r in R], 0) + np.median([r["slow_corr"] for r in R], 0))[IU].argsort().argsort(); s = {}
    for q in itertools.permutations(free): m = np.arange(16); m[free] = q; s[q] = -np.corrcoef(C, D[m][:, m][IU])[0, 1]
    return dict(fit=float(s[tuple(free)]), rank=int(1 + sum(v > s[tuple(free)] for v in s.values())), arrangements=len(s))
def main():
    import mne
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    X = np.array([pos[c] / np.linalg.norm(pos[c]) for c in CH]); D = np.linalg.norm(X[:, None] - X[None], axis=2); R = sorted(json.loads((OUT / "recordings.json").read_text()), key=lambda r: (r["time"], r["run"])); name = lambda r: f"{r['person']}/{r['run']}"
    seen, U, copies = {}, [], []
    for r in R:
        if r["digest"] in seen: copies.append([seen[r["digest"]], name(r)])
        else: seen[r["digest"]] = name(r); U.append(r)
    odd = [name(r) for r in U if r["time"].startswith(ODD_DAY)]; V = np.array([np.r_[np.array(r["band_corr"])[IU], np.log(r["ratio"]), r["alpha"]] for r in U]); V = (V - V.mean(0)) / V.std(0); d = np.linalg.norm(V[:, None] - V[None], axis=2); np.fill_diagonal(d, np.inf)
    near = {name(r): [U[j]["person"] for j in np.argsort(d[i])[:3]] for i, r in enumerate(U)}; K = [r for r in U if name(r) not in odd]; F = np.array([r["feedback"] for r in K])[:, ::2]; out = lambda S: collections.Counter("timeout" if q == 0 else "hit" if q == k else "miss" for r in S for q, k in zip(r["results"], r["codes"]))
    s = dict(copies=copies, odd_runs={n: near[n] for n in odd}, others_nearest_is_same_person=float(np.mean([near[name(r)][0] == r["person"] for r in K])), unique=len(U), keep=[name(r) for r in K], trials=24 * len(K), outcomes=out(K), distinct_orders=len({r["sequence"] for r in K}),
        first_of_pair=dict(trials=F.size, at_least_1_5s=float((F >= 1.5).mean()), at_least_2_5s=float((F >= 2.5).mean()), per_person={p: int(sum((np.array(r["feedback"])[::2] >= 1.5).sum() for r in K if r["person"] == p)) for p in sh.SPLIT["development"]}),
        electrode_order=dict(everyone=order_fit(K, D), each={p: order_fit([r for r in K if r["person"] == p], D)["rank"] for p in sh.SPLIT["development"]}), missing_samples={name(r): round(r["not_valid"], 3) for r in K if r["not_valid"] > .01})
    json.dump(s, open(OUT / "runs.json", "w"), indent=1); print(json.dumps(s, indent=1))
if __name__ == "__main__": main()
