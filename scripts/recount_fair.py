"""Separate recount of results/fair_v1 from its saved answers; shares no code with run_fair.py. Also post hoc looks at forearm muscles (no new model).
Writes results/fair_v1/recount.json."""
import json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; F = R / "results/fair_v1"; Z = np.load(F / "predictions.npz"); S = json.loads((F / "summary.json").read_text()); rng = np.random.default_rng(424242)
SEQ = {(r["person"], r["session"] - 1): r["offline"]["sequence"] for r in json.loads((R / "results/openbmi_audit/recordings.json").read_text())}; COMMON = max(set(SEQ.values()), key=list(SEQ.values()).count)
def rows(t): return list(zip(*(Z[f"{t}__{k}"].tolist() for k in ("who", "sitting", "trial", "y", "score"))))
O, P = rows("openbmi"), rows("physionet"); assert all("LR"[y] == SEQ[w, s][t] for w, s, t, y, _ in O); assert all(t >= 15 and t % 15 % 2 == 0 for *_, t, _, c in P if c)
def score(R_, p, keep=lambda w, s: True):
    n = {}
    for (w, s, t, y, c), a in zip(R_, p):
        if c and keep(w, s): h = n.setdefault(w, [[0, 0], [0, 0]])[y]; h[0] += a == y; h[1] += 1
    return {w: [a / b for a, b in v] for w, v in n.items()}
mean = lambda d: float(np.mean([sum(v) / 2 for v in d.values()])); hand = lambda d: np.mean(list(d.values()), 0).round(4).tolist(); G = lambda k: Z[k].tolist()
def ci(v): v = np.asarray(v, float); b = rng.choice(v, (20000, len(v))).mean(1); m = v.mean(); lo, hi = np.percentile(b, [2.5, 97.5]); return dict(value=float(m), ci95=[float(lo), float(hi)], wide=[float(m + 1.5 * (lo - m)), float(m + 1.5 * (hi - m))])
def p_orders(p, keep=lambda w, s: True, n=1000):
    seqs = sorted(set(SEQ.values())); i = [j for j, r in enumerate(O) if r[4] and keep(r[0], r[1])]; w = np.array([O[j][0] for j in i]); q = np.array([seqs.index(SEQ[O[j][0], O[j][1]]) for j in i]); t = np.array([O[j][2] for j in i]); a = np.array(p)[i]; real = mean(score(O, p, keep)); hit = 0; W = [np.flatnonzero(w == u) for u in np.unique(w)]
    for _ in range(n):
        y = np.stack([rng.permutation([0] * 50 + [1] * 50) for _ in seqs])[q, t]; hit += np.mean([np.mean([(a[u][y[u] == c] == c).mean() for c in (0, 1)]) for u in W]) >= real - 1e-12
    return (hit + 1) / (n + 1)
out, worst = {}, 0
for k in Z.files:
    if k.count("__") == 2: t, a, h = k.split("__"); d = score(O if t == "openbmi" else P, G(k)); s = S["tables"][f"{t}|{a}|{h}"]; worst = max(worst, abs(mean(d) - s["balanced"]), *np.abs(np.array(hand(d)) - np.round(s["recall"], 4))); out[k] = dict(score=mean(d), left_right=hand(d))
print("largest difference from the run:", worst); assert worst < 2e-4
b, s = score(P, G("physionet__move__both")), score(P, G("physionet__move__same")); out["gain"] = ci([sum(b[w]) / 2 - sum(s[w]) / 2 for w in b]); assert abs(out["gain"]["value"] - S["changes"]["physionet|move|both minus same"]["change"]) < 1e-9
others = lambda w, s: SEQ[w, s] != COMMON; no41 = lambda w, s: others(w, s) and (w, s) != ("L41", 0)
for h in ("transfer", "alone"):
    p = G(f"openbmi__move__{h}"); out[f"{h}_parts"] = dict(p=p_orders(p), **{n: dict(score=mean(score(O, p, f)), left_right=hand(score(O, p, f)), recordings=sum(f(*k) for k in SEQ)) for n, f in (("common", lambda w, s: not others(w, s)), ("others", others), ("others_without_L41_1", no41))}, session=[mean(score(O, p, lambda w, s, k=k: s == k)) for k in (0, 1)])
out["precue_p"] = {h: p_orders(G(f"openbmi__move_precue__{h}")) for h in ("transfer", "alone")}
# post hoc: forearm muscles
m = {w: sum(v) / 2 for w, v in score(O, G("openbmi__muscle__alone")).items()}; ids = sorted(m)
for h in ("transfer", "alone"):
    b = {w: sum(v) / 2 for w, v in score(O, G(f"openbmi__move__{h}")).items()}; e = dict(correlation=float(np.corrcoef([m[w] for w in ids], [b[w] for w in ids])[0, 1]))
    for n, f in (("muscle_55_or_less", lambda v: v <= .55), ("between", lambda v: .55 < v <= .7), ("muscle_over_70", lambda v: v > .7)): g = [b[w] for w in ids if f(m[w])]; e[n] = dict(people=len(g), brain=ci(g), muscle=float(np.mean([m[w] for w in ids if f(m[w])])))
    d = []
    for w in ids:
        for_c = []
        for c in (0, 1):
            r = [(a == c, u == c) for (x, _, _, y, k), a, u in zip(O, G(f"openbmi__move__{h}"), G("openbmi__muscle__alone")) if k and x == w and y == c]; x1, x0 = [a for a, u in r if u], [a for a, u in r if not u]
            if x1 and x0: for_c.append((np.mean(x1), np.mean(x0)))
        if for_c: d.append(np.mean(for_c, 0))
    d = np.array(d); e["brain_when_muscle_right"], e["brain_when_muscle_wrong"], e["difference"] = ci(d[:, 0]), ci(d[:, 1]), ci(d[:, 0] - d[:, 1]); out[f"muscle_vs_{h}"] = e
json.dump(out, open(F / "recount.json", "w"), indent=1)
for k in ("gain", "transfer_parts", "alone_parts", "precue_p", "muscle_vs_transfer", "muscle_vs_alone"): print(k, json.dumps(out[k], default=float))
