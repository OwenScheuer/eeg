"""Can the left/right order alone give the answer to a model trained on other people? Labels and saved predictions only; opens no signals.
Writes results/order_check/summary.json. Post hoc check, 2026-12-29."""
import collections, csv, json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/order_check"
def majority(rows, need_other_order=False):
    """rows: (person, slot, order string). Guess each trial from its number, by majority among other people; ties count half."""
    s = []
    for p, slot, o in rows:
        T = [q for r, k, q in rows if r != p and k == slot and not (need_other_order and q == o)]
        m = np.array([[c == "R" for c in q] for q in T]).mean(0); y = np.array([c == "R" for c in o]); s.append(np.where(m == .5, .5, (m > .5) == y))
    return s
def drift(orders, start=0):
    """Best score a straight-line drift over the sitting could reach on these orders (fitted on them, so an upper guide)."""
    n = len(orders[0]); t = np.tile(np.arange(n)[start:], len(orders)); y = np.array([[c == "R" for c in o][start:] for o in orders]).ravel()
    return max(float(((s * (t - c) > 0) == y).mean()) for c in np.arange(start - .5, n) for s in (1, -1))
def interval(per_person, seed=20261229):
    v = np.array(per_person); b = np.random.default_rng(seed).choice(v, (10000, len(v))).mean(1); return [round(100 * float(x), 1) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]
def openbmi():
    R = json.loads((ROOT / "results/openbmi_audit/recordings.json").read_text()); rows = [(r["person"], 0, r["offline"]["sequence"]) for r in R]; C = collections.Counter(o for _, _, o in rows); top, n = C.most_common(1)[0]
    s = majority(rows); d = majority(rows, True); rng = np.random.default_rng(20261229); chance = [drift(["".join(rng.permutation(list(top)))], 15) for _ in range(500)]
    return dict(recordings=len(rows), distinct_orders=len(C), sizes=sorted(C.values(), reverse=True), people_with_common=len({p for p, _, o in rows if o == top}), other_order_recordings=len(rows) - n, other_order_people=len({p for p, _, o in rows if o != top}),
        trial_number_guess_from16=100 * float(np.mean([x[15:].mean() for x in s])), trial_number_guess_other_orders_only_from16=100 * float(np.mean([x[15:].mean() for x in d])), drift_common_order_from16=100 * drift([top], 15), drift_random_orders_median_and_95=[100 * float(x) for x in np.percentile(chance, [50, 95])])
def physionet():
    P = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); G = collections.defaultdict(list)
    for r in P: G[r["person"], int(r["run"])].append(r)
    G = {k: sorted(v, key=lambda r: int(r["trial"])) for k, v in G.items()}; n = collections.Counter(len(v) for v in G.values()); out = dict(trials_per_run=dict(n), runs=sorted({k[1] for k in G}))
    L = n.most_common(1)[0][0]; G = {k: v for k, v in G.items() if len(v) == L}; labels = {k: "".join("R" if r["label"] == "1" else "L" for r in v) for k, v in G.items()}; out["used_recordings"] = len(G)
    rows = [(p, run, o) for (p, run), o in labels.items() if run in (8, 12)]; s = majority(rows); C = collections.Counter((k, o) for _, k, o in rows)
    out["distinct_orders"] = {k: len({o for _, q, o in rows if q == k}) for k in (8, 12)}; out["largest_shared"] = {k: max(v for (q, _), v in C.items() if q == k) for k in (8, 12)}
    by = collections.defaultdict(list); [by[r[0]].append(x.mean()) for r, x in zip(rows, s)]; out["trial_number_guess"] = interval([np.mean(v) for v in by.values()])
    model = {}
    for col in ("motor8:align", "motor8_precue:align"):
        easy, hard, h = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        for (p, k, o), x in zip(rows, s):
            for r, g in zip(G[p, k], x):
                ok = r[col] == r["label"]; h[p].append(ok)
                if g != .5: (easy if g == 1 else hard)[p].append(ok)
        both = sorted(set(easy) & set(hard)); model[col] = dict(all=interval([np.mean(v) for v in h.values()]), where_trial_number_is_right=interval([np.mean(easy[p]) for p in both]), where_it_is_wrong=interval([np.mean(hard[p]) for p in both]), difference=interval([np.mean(easy[p]) - np.mean(hard[p]) for p in both]), people=len(both))
    out["model"] = model; return out
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); r = dict(openbmi=openbmi(), physionet=physionet()); json.dump(r, open(OUT / "summary.json", "w"), indent=1); print(json.dumps(r, indent=1))
