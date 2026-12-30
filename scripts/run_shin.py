"""Dry-electrode tests on Shin2022 (docs/SHIN_PLAN.md). Development people only. Nothing is tuned on Shin2022 scores.
Usage: run_shin.py features | --lock | run      Four low-priority workers."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import datetime as dt, itertools, json, multiprocessing as mp, pickle, sys, time
import numpy as np
import eeg_baseline as eb, eye_check as ec, personalize as pz, run_calibration as rc, run_openbmi as ro, run_live as rl, live, shin as sh
from audit_physionet_quality import read_edf

ROOT = eb.ROOT; CFG, OUT = ROOT / "configs/shin_v1.json", ROOT / "results/shin_v1"; FEATURES = OUT / "features"; WORKERS = 4
USE = "F3 Fz F4 C3 Cz C4 P3 Pz P4 Po7 Oz Po8 Fp1 Fp2".split(); NINE = USE[:9]
LAY = {"nine": NINE, "unicorn": eb.LAYOUTS["unicorn"], "back": "Pz Po7 Oz Po8".split()}
PIPES = {"nine": ("nine", False), "nine_eyeclean": ("nine", True), "unicorn": ("unicorn", False), "unicorn_eyeclean": ("unicorn", True), "back": ("back", False)}
STARTS = {4: (0, 2, 4), 6: (0, 2, 4, 6)}                       # scoring begins after this many runs: amounts of practice compared, in runs
PULL, GATE, P_MAX, EYE_COST, N_SHUFFLE = 10, .60, .05, .03, 200
MIN_STEER, NO_EYE = 1.5, ("D08",)                              # seconds; D08's Fp1 is broken
SECONDS, SPEEDS, BLOCKS = 2., (.5, 1., 2.), rl.BLOCK_SIZES     # pretend cursor: typical evidence reaches a side in 2 s
WINDOWS = ("steer", "target", "pre")
EXCLUDED = {(e["person"], e["run"]) for e in json.loads((ROOT / "configs/shin_exclusions.json").read_text())["excluded"]}

# ---------- features ----------
def runs_in_order(p):
    """The person's kept runs, oldest first, by the time stored in the file."""
    r = [(dt.datetime.fromisoformat(sh.header(sh.path(p, k).read_bytes())[3]["StorageTime"]), k) for k in sh.RUNS if (p, k) not in EXCLUDED]; assert len({t for t, _ in r}) == len(r); return [k for _, k in sorted(r)]
def pick(x, names): low = [c.lower() for c in names]; return x[[low.index(c.lower()) for c in USE]]
def spans(t):
    """Sample ranges of one trial: steering, target only, before the target. Never past the end of steering."""
    s = t["start"]; return dict(steer=(s + 125, min(s + 625, t["stop"])), target=(s - 375, s), pre=(t["shown"] - 500, t["shown"]))
def run_features(x, T, cursor):
    """x: 14 sensors x samples at 250 per second. Covariances per window, band and trial, the slow eye signal, and where the original cursor was."""
    ok = np.array([t["stop"] - t["start"] >= MIN_STEER * sh.FS for t in T]); C = {w: np.tile(np.eye(len(x)), (len(T), len(eb.BANDS), 1, 1)) for w in WINDOWS}
    for b, band in enumerate(eb.BANDS):
        y = ro.causal(x, band, sh.FS)
        for i, t in enumerate(T):
            for w, (lo, hi) in spans(t).items():
                if w != "steer" or ok[i]: assert lo >= 0 and hi > lo; s = y[:, lo:hi]; C[w][i, b] = s @ s.T / (hi - lo)
    d = ro.causal(x[12:13] - x[13:14], ec.SLOW, sh.FS)[0]; d = np.clip(d / np.median(np.abs(d)), -6, 6); step = lambda s, n: [d[s + round(i * 62.5):s + round((i + 1) * 62.5)].mean() for i in range(n)]
    eye = np.array([step(t["shown"], 7) + step(t["start"], 6) for t in T]); f = ro.causal(x, ec.BROAD, sh.FS); broad = f @ f.T / f.shape[1]
    return dict(C, use=ok, eye=eye, broad=broad / np.trace(broad), cursor=np.array([cursor[spans(t)["steer"][1] - 1] - 2047 if o else 0 for t, o in zip(T, ok)]))
def person_shin(p):
    out = []
    for r, run in enumerate(runs_in_order(p)):
        d = sh.load(p, run); T = sh.trials(d); y = np.array([t["y"] for t in T]); assert len(T) == 24 and (y[1::2] == 1 - y[::2]).all(); x = pick(d["x"], sh.CHANNELS)
        f = run_features(x, T, d["states"]["CursorPosX"]); out.append(dict(f, x=x, y=y, name=run, lost=float((d["states"]["Validation1"] == 0).mean()), code=np.array([t["code"] for t in T]), result=np.array([t["result"] for t in T]), times=np.array([[t["shown"], t["start"], t["stop"], t["end"]] for t in T])))
    return out
def mixer(layout, M=None): n = len(LAY[layout]); return (np.eye(n) - 1 / n) @ (np.eye(len(USE)) if M is None else M)[[USE.index(c) for c in LAY[layout]]]
def person_physionet(p):
    ix = [eb.CHANNELS.index(c) for c in USE]; post, y, broad, recs = [], [], 0, []
    for (x, cues, lab), r in zip(eb.load_person(p), eb.RUNS):
        post.append(eb.window_covariances(x, cues, "post", eb.BANDS)[..., ix, :][..., ix]); y += list(lab); f = ec.causal(x[ix], ec.BROAD); broad = broad + f @ f.T / f.shape[1]
        ann = read_edf(rl.DATA / p / f"{p}R{r:02d}.edf")[2]; a = np.array([round(o * eb.FS) for o, _, _ in ann]); code = np.array([int(c[1]) for *_, c in ann]); assert list(a[1::2]) == list(cues); recs.append((x[ix], a, None, code))
    return dict(post=np.concatenate(post), y=np.array(y), broad=broad / np.trace(broad), live=rl.person_windows(mixer("nine"), recs, False))
def gather_physionet(ids, parts): return dict(ids=np.array(ids), post=np.concatenate([p["post"] for p in parts]), y=np.concatenate([p["y"] for p in parts]), broad=np.stack([p["broad"] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids)))
def gather_shin(ids, parts):
    """One row per trial, people in turn, each person's runs in the order they were recorded."""
    R = [(p, k, r) for p, q in zip(ids, parts) for k, r in enumerate(q)]; cat = lambda k: np.concatenate([r[k] for *_, r in R])
    return dict({k: cat(k) for k in (*WINDOWS, "use", "eye", "cursor", "y", "code", "result", "times")}, ids=np.array(ids), broad=np.stack([np.mean([r["broad"] for r in q], 0) for q in parts]), who=np.repeat([p for p, *_ in R], 24), run=np.repeat([k for _, k, _ in R], 24), trial=np.tile(np.arange(24), len(R)), lost=np.repeat([r["lost"] for *_, r in R], 24))

# ---------- decoder ----------
def cleaner(broad):
    """Subtracts what Fp1 and Fp2, each measured against the centre nine, predict. Least squares, no labels."""
    C = np.mean(broad, 0); R = np.zeros((2, len(USE))); R[:, :9] = -1 / 9; R[0, 12] = R[1, 13] = 1; return np.eye(len(USE)) - C @ R.T @ np.linalg.pinv(R @ C @ R.T, rcond=1e-8, hermitian=True) @ R
def layout(C, A): X = A @ C @ A.T; return X / np.trace(X, axis1=-2, axis2=-1)[..., None, None]
def shin_inputs(S, pipe, window):
    """Each person's cleaning weights come from the other people."""
    lay, clean = PIPES[pipe]
    if not clean: return layout(S[window], mixer(lay))
    X = np.empty((len(S["y"]), len(eb.BANDS), len(LAY[lay]), len(LAY[lay])))
    for p in S["ids"]: X[S["who"] == p] = layout(S[window][S["who"] == p], mixer(lay, cleaner(S["broad"][(S["ids"] != p) & ~np.isin(S["ids"], NO_EYE)])))
    return X
def train(D, pipe, people=None):
    """(population average, model, LDA weights) from PhysioNet people only."""
    lay, clean = PIPES[pipe]; ids = D["ids"] if people is None else people; X = layout(D["post"], mixer(lay, cleaner(D["broad"][np.isin(D["ids"], ids)]) if clean else None)); return rc.population(dict(X=X, **{k: D[k] for k in ("y", "who", "run", "trial")}), ids)
def reference(X, use, trial, pop, before=None, n0=0):
    """For each trial of one person, in order: the average of their earlier complete pairs, blended with the population. `before`, n0: total and number of practice trials already seen."""
    W = X * use[:, None, None, None]; S = np.concatenate([np.zeros((1, *pop.shape)), np.cumsum(W, 0)]); N = np.append(0, np.cumsum(use)); j = np.arange(len(X)) - trial % 2; return (pz.PRIOR * pop + (0 if before is None else before) + S[j]) / (pz.PRIOR + n0 + N[j])[:, None, None, None]
def z(m, X, R): return (eb.features(rc.whiten(X, R), m["F"]) - m["mu"]) / m["sd"]
def transfer(S, X, model, use, aligned=True):
    """Test 1: right-minus-left evidence for every trial, from a model that never saw Shin2022."""
    pop, m, lda = model; out = np.full(len(X), np.nan)
    for p in S["ids"]: i = np.flatnonzero(S["who"] == p); R = reference(X[i], use[i], S["trial"][i], pop) if aligned else np.broadcast_to(pop, X[i].shape); out[i] = rc.run_logits(lda, z(m, X[i], R)[None])[0]
    return out
def practice(S, X, model, use, shuffles=0):
    """Test 3: {(first scored run, arm, runs of practice): evidence}, NaN before the first scored run. Practice is always earlier than scoring."""
    pop, m, lda = model; out = {}; fake = []; put = lambda k, i, l: out.setdefault(k, np.full(len(X), np.nan)).__setitem__(i, l); rng = np.random.default_rng(eb.SEED)
    for p in S["ids"]:
        mine = S["who"] == p; w = {}
        for n in sorted({a for v in STARTS.values() for a in v}):
            c = np.flatnonzero(mine & (S["run"] < n) & use); total = X[c].sum(0) if n else np.zeros_like(pop); R = (pz.PRIOR * pop + total) / (pz.PRIOR + len(c)); tuned = lda
            tune = lambda Y: pz.fine_tune([q.repeat(len(Y), *[1] * (q.ndim - 1)) for q in lda], pz.T(np.repeat(z(m, X[c], np.broadcast_to(R, X[c].shape))[None], len(Y), 0)), pz.T(Y), pz.T(np.stack([pz.cal_weights(y) for y in Y])), pz.T(np.full(len(Y), PULL)))
            if n: tuned = tune(S["y"][c][None])
            for s, amounts in STARTS.items():
                if n not in amounts: continue
                e = np.flatnonzero(mine & (S["run"] >= s)); Zf = z(m, X[e], np.broadcast_to(R, X[e].shape)); Zl = z(m, X[e], reference(X[e], use[e], S["trial"][e], pop, total, len(c)))
                for arm, P in (("free", lda), ("label", tuned)): put((s, arm, n), e, rc.run_logits(P, Zf[None])[0]); put((s, arm + "_live", n), e, rc.run_logits(P, Zl[None])[0])
                if shuffles and (s, n) == (4, 4): Y = np.stack([rng.permutation(S["y"][c]) for _ in range(shuffles)]); f = np.full((shuffles, len(X)), np.nan); f[:, e] = rc.run_logits(tune(Y), np.repeat(Zf[None], shuffles, 0)); fake.append(f)
    return out, np.where(np.isnan(np.stack(fake)), 0, np.stack(fake)).sum(0) if fake else None

# ---------- scores ----------
def people(S, l, mask):
    """{person: balanced accuracy and accuracy per class}. l: evidence, above zero means right."""
    out = {}
    for p in S["ids"]:
        r = [(l[i] > 0) == c for c in (0, 1) for i in [mask & (S["who"] == p) & (S["y"] == c)]]
        if min(map(len, r)): assert not np.isnan(l[mask & (S["who"] == p)]).any(); out[p] = dict(balanced=float(np.mean([v.mean() for v in r])), recall=[float(v.mean()) for v in r], trials=int(sum(map(len, r))))
    return out
def exact(v):
    """One-sided sign-flip test over people: how often random signs give a mean at least this high."""
    v = np.asarray(v, float); f = np.array(list(itertools.product((1, -1), repeat=len(v)))) @ v; return float((f >= v.sum() - 1e-12).mean())
def table(per): b = np.array([v["balanced"] for v in per.values()]); return ro.table(per) | dict(p=exact(b - .5), trials=sum(v["trials"] for v in per.values()))
def change(a, b): k = [p for p in b if p in a]; a, b = ({p: q[p] for p in k} for q in (a, b)); return ro.change(a, b) | dict(p=exact([a[p]["balanced"] - b[p]["balanced"] for p in k]), people=len(k))
def holm(ps):
    adj, hi = [0.] * len(ps), 0
    for r, j in enumerate(np.argsort(ps)): hi = max(hi, min(1, ps[j] * (len(ps) - r))); adj[j] = float(hi)
    return adj
near_half = lambda t: t["ci95"][0] <= .5

def gate(D):
    """Aligned decoder on PhysioNet itself: person-grouped folds, first-of-pair trials of recordings 2 and 3."""
    out = {}
    for pipe in ("nine", "unicorn"):
        X = layout(D["post"], mixer(pipe)); l = np.full(len(D["y"]), np.nan); d = dict(X=X, **{k: D[k] for k in ("y", "who", "run", "trial")})
        for held in eb.make_folds(): h = np.isin(D["who"], held); pop, m, _ = rc.population(d, np.setdiff1d(D["ids"], held)); l[h] = 2 * eb.predict(m, pz.align({k: v[h] for k, v in d.items()}, pop)) - 1
        out[pipe] = l
    return out
def analyse(D, S, shuffles=N_SHUFFLE):
    """Tests 1 and 3 with their controls."""
    first = S["trial"] % 2 == 0; use = S["use"]; every = np.ones(len(use), bool); clean_people = ~np.isin(S["who"], NO_EYE); L, per, C = {}, {}, {}
    for pipe in PIPES:
        ok = clean_people if PIPES[pipe][1] else every; model = train(D, pipe); X = shin_inputs(S, pipe, "steer"); L[f"{pipe}|transfer"] = transfer(S, X, model, use); per[f"{pipe}|transfer"] = people(S, L[f"{pipe}|transfer"], first & use & ok)
        if pipe == "back": continue
        L[f"{pipe}|unaligned"] = transfer(S, X, model, use, False); per[f"{pipe}|unaligned"] = people(S, L[f"{pipe}|unaligned"], first & use & ok)
        T, fake = practice(S, X, model, use, shuffles if pipe == "nine" else 0)
        for (s, arm, n), l in T.items(): k = f"{pipe}|from{s}|{arm}{n}"; L[k] = l; per[k] = people(S, l, first & use & ok & (S["run"] >= s))
        if fake is not None: scrambled = [float(np.mean([v["balanced"] for v in people(S, f, first & use & (S["run"] >= 4)).values()])) for f in fake]
        if PIPES[pipe][1]: continue
        for w in ("target", "pre"): Y = shin_inputs(S, pipe, w); L[f"{pipe}|{w}"] = transfer(S, Y, model, every); per[f"{pipe}|{w}"] = people(S, L[f"{pipe}|{w}"], first)
        T, _ = practice(S, Y, model, every); L[f"{pipe}|pre|label4"] = T[4, "label", 4]; per[f"{pipe}|pre|label4"] = people(S, T[4, "label", 4], first & (S["run"] >= 4))
    m = first & use & clean_people; L["forehead"] = np.full(len(use), np.nan); L["forehead"][m] = 2 * ec.cv_lda(S["eye"][m], S["y"][m], S["who"][m], [[p] for p in np.unique(S["who"][m])]) - 1; per["forehead"] = people(S, L["forehead"], m)
    L["cursor"] = S["cursor"].astype(float); per["cursor"] = people(S, L["cursor"], first & use); full = first & use & (S["lost"] < .01); per["nine|transfer|no lost data"] = people(S, L["nine|transfer"], full)
    c = lambda a, b: C.setdefault(f"{a} minus {b}", change(per[a], per[b]))
    for q in ("nine", "unicorn"):
        c(f"{q}|transfer", f"{q}|unaligned"); c(f"{q}_eyeclean|transfer", f"{q}|transfer")
        for e in (q, f"{q}_eyeclean"):
            for s, amounts in STARTS.items():
                for n in amounts[1:]:
                    c(f"{e}|from{s}|label{n}", f"{e}|from{s}|free{n}")
                    for arm in ("free", "label"): c(f"{e}|from{s}|{arm}{n}", f"{e}|from{s}|free0"); n > 2 and c(f"{e}|from{s}|{arm}{n}", f"{e}|from{s}|{arm}{n-2}")
        for s, amounts in STARTS.items():
            for n in amounts:
                c(f"{q}|from{s}|free_live{n}", f"{q}|from{s}|free{n}"); c(f"{q}|from{s}|label_live{n}", f"{q}|from{s}|label{n}"); c(f"{q}_eyeclean|from{s}|label{n}", f"{q}|from{s}|label{n}")
    tables = {k: table(v) for k, v in per.items()}; agree = {}
    for k in ("nine|transfer", "nine|from4|label4", "unicorn|transfer"):
        for other in ("cursor", "forehead"): i = first & use & (S["run"] >= (4 if "from4" in k else 0)) & (clean_people if other == "forehead" else every); v = list(ec.agreement((L[k][i] > 0).astype(int), (L[other][i] > 0).astype(int), S["y"][i], S["who"][i]).values()); agree[f"{k} when {other} right minus wrong"] = dict(mean=float(np.mean(v)), ci95=ec.interval(v), people=len(v))
    for k in ("nine|transfer", "unicorn|transfer"): bad = first & use & ((L["cursor"] > 0) != S["y"]); b = people(S, L[k], bad); tables[f"{k}|original cursor on the wrong side"] = table(b)
    def verdict(q):
        t = tables[f"{q}|transfer"]; r = dict(range_above_half=t["wide"][0] > .5, exact_p=t["p"] <= P_MAX, survives_eye_removal=C[f"{q}_eyeclean|transfer minus {q}|transfer"]["change"] > -EYE_COST, clean_before_target=near_half(tables[f"{q}|pre"])); return r | dict(passed=all(r.values()))
    a, b = "nine|from4|label4", "nine|from4|free4"; three = dict(gain_above_zero=C[f"{a} minus {b}"]["wide"][0] > 0, survives_eye_removal=C[f"nine_eyeclean|from4|label4 minus {a}"]["change"] > -EYE_COST, leads_without_eyes=C["nine_eyeclean|from4|label4 minus nine_eyeclean|from4|free4"]["change"] > 0, clean_before_target=near_half(tables["nine|pre|label4"]))
    second = ["nine|from4|label4 minus nine|from4|free0", "nine|from4|label4 minus nine|from4|label2", "nine|from6|label6 minus nine|from6|label4", "nine|from4|free4 minus nine|from4|free0"]
    out = dict(tables=tables, changes=C, test1=verdict("nine"), test1_unicorn=verdict("unicorn"), test3=three | dict(passed=all(three.values())), secondary=[dict(name=k, p=C[k]["p"], p_holm=q) for k, q in zip(second, holm([C[k]["p"] for k in second]))], agreement=agree,
        left_out=dict(first_of_pair=int(first.sum()), short=int((first & ~use).sum()), short_by_side=[int((first & ~use & (S["y"] == c)).sum()) for c in (0, 1)], by_person={p: int((first & ~use & (S["who"] == p)).sum()) for p in S["ids"]}))
    if shuffles: out["scrambled"] = dict(mean=float(np.mean(scrambled)), max=max(scrambled), observed=tables[a]["balanced"], p=(1 + sum(v >= tables[a]["balanced"] for v in scrambled)) / (shuffles + 1))
    return out, L, per

# ---------- test 4 ----------
def live_model(ids, parts):
    """The live decoder on the centre nine, and the typical size of its evidence while PhysioNet people imagine moving."""
    W = {p: q["live"] for p, q in zip(ids, parts)}; m = rl.fit(W, list(ids), USE, mixer("nine")); m["settings"] = dict(half_life=.5, move=0, hand=0); v = []
    for w in W.values(): k = w["code"] > 0; v.append(live.readout(m["hand"], rc.whiten(w["X"][k], rl.ref(m["pop"], w["S"][k], w["n"][k]))))
    return m, float(np.sqrt(np.mean(np.concatenate(v) ** 2)))
def replay(a):
    """One person, all kept runs in order, through live.Pipeline at 250 samples per second in uneven blocks. No labels go in."""
    os.nice(10); model, xs = a; P = live.Pipeline(model); out = []
    for x in xs:
        P.new_stream(); u = [v for b in live.ReplaySource(x, USE, sh.FS, BLOCKS) for v in P.push(b)]; out.append((np.array([v["end"] for v in u]) * sh.FS / live.FS, np.array([v["hand"] for v in u])))
    return out
def drive(v, step):
    """A cursor from the middle. v: evidence per update. Returns (side reached: -1, 1 or 0, updates needed)."""
    p = np.cumsum(v * step); h = np.flatnonzero(np.abs(p) >= 1); return (int(np.sign(p[h[0]])), int(h[0]) + 1) if len(h) else (0, len(v))
def hits(v, step):
    """How often it reaches a side when it restarts in the middle after each hit."""
    n = 0
    while len(v): s, k = drive(v, step); n += s != 0; v = v[k:]
    return n
def steering(S, streams, scale):
    hop = live.HOP / live.FS; first = S["trial"] % 2 == 0; res = {}; per = {}
    seg = lambda i, lo, hi: (lambda e, h: h[(e > lo) & (e <= hi)])(*streams[S["who"][i]][S["run"][i]])
    for speed in SPEEDS:
        step = speed * hop / SECONDS / scale; rows = []
        for i in range(len(S["y"])):
            _, a, b, end = S["times"][i]; v = seg(i, a, b); side, k = drive(v, step); want = 2 * S["y"][i] - 1; o = "correct" if side == want else "wrong" if side else "timeout" if b - a >= 5.9 * sh.FS else "cut short"
            rest = seg(i, end, S["times"][i + 1][0]) if S["trial"][i] < 23 else np.empty(0); rows.append((o, k * hop if side else np.nan, hits(v, step), len(v) * hop, hits(rest, step), len(rest) * hop))
        o = np.array([r[0] for r in rows]); num = np.array([r[1:] for r in rows]); q = {}
        for p in S["ids"]:
            i = first & (S["who"] == p); side = lambda f: float(np.mean([f(i & (S["y"] == c)) for c in (0, 1)])); q[p] = {k: side(lambda j: (o[j] == k).mean()) for k in ("correct", "wrong", "timeout", "cut short")}
            orig = np.where(S["result"] == 0, "timeout", np.where(S["result"] == S["code"], "correct", "wrong")); q[p] |= {f"original {k}": side(lambda j: (orig[j] == k).mean()) for k in ("correct", "wrong", "timeout")}
            j = S["who"] == p; q[p] |= dict(lead=q[p]["correct"] - q[p]["wrong"], steer_per_minute=float(num[j, 1].sum() / num[j, 2].sum() * 60), rest_per_minute=float(num[j, 3].sum() / num[j, 4].sum() * 60), seconds=float(np.nanmedian(num[i & (o == "correct"), 0])) if (i & (o == "correct")).any() else None)
        per[speed] = q; keys = [k for k in q[S["ids"][0]] if k != "seconds"]; res[str(speed)] = {k: dict(mean=float(np.mean([v[k] for v in q.values()])), ci95=ec.interval([v[k] for v in q.values()])) for k in keys} | dict(lead_p=exact([v["lead"] for v in q.values()]), seconds_when_correct=float(np.median([v["seconds"] for v in q.values() if v["seconds"] is not None] or [np.nan])), by_side={str(c): {k: float((o[first & (S["y"] == c)] == k).mean()) for k in ("correct", "wrong", "timeout", "cut short")} for c in (0, 1)})
    return res, per

# ---------- running ----------
def make(a):
    s, p = a; f = FEATURES / s / f"{p}.pkl"
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".part"); t.write_bytes(pickle.dumps(dict(shin=person_shin, physionet=person_physionet)[s](p))); t.rename(f)
def load(s, ids): return [pickle.loads((FEATURES / s / f"{p}.pkl").read_bytes()) for p in ids]
CODE = ["scripts/run_shin.py", "scripts/shin.py", "scripts/run_openbmi.py", "scripts/run_live.py", "scripts/live.py", "scripts/run_calibration.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/shin_split.json", "configs/shin_exclusions.json", "configs/shin_published_sha256.txt", "configs/physionet_split.json", "docs/SHIN_PLAN.md", "results/personalize_v1/predictions.csv"]
def settings(): return json.loads(json.dumps(dict(name="shin_v1", plan="docs/SHIN_PLAN.md", sensors=USE, layouts=LAY, pipes=PIPES, practice={str(k): v for k, v in STARTS.items()}, pull=PULL, prior=pz.PRIOR, gate=GATE, p_max=P_MAX, eye_cost=EYE_COST, n_shuffle=N_SHUFFLE, min_steer=MIN_STEER, no_eye=NO_EYE, widen=ro.WIDEN, cursor_seconds=SECONDS, speeds=SPEEDS, seed=eb.SEED, folds=eb.make_folds(), code_sha256={p: ro.sha(p) for p in CODE})))
if __name__ == "__main__":
    os.nice(10); what = sys.argv[1]; t0 = time.time(); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True)
    if what == "features":
        with mp.get_context("spawn").Pool(WORKERS) as pool:
            for i, _ in enumerate(pool.imap_unordered(make, [("shin", p) for p in sh.SPLIT["development"]] + [("physionet", p) for p in eb.SPLIT["development"]]), 1): i % 20 == 0 and say(i)
    elif what == "--lock": assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", ro.sha("configs/shin_v1.json"))
    elif what == "run":
        import csv
        assert json.loads(CFG.read_text()) == settings(), "code or settings differ from the locked config"; assert not (OUT / "summary.json").exists() and not (OUT / "gate.json").exists(), "already run once"
        ids = eb.SPLIT["development"]; parts = load("physionet", ids); D = gather_physionet(ids, parts); G = gate(D); old = list(csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))); assert [int(r["unicorn:align"]) for r in old] == [int(v > 0) for v in G["unicorn"]], "the earlier Unicorn result is not reproduced"; say("earlier Unicorn predictions reproduced exactly")
        g = {k: table(people(D, l, (D["trial"] % 2 == 0) & (D["run"] > 0))) for k, l in G.items()} if len(ids) <= 20 else {k: ro.table(people(D, l, (D["trial"] % 2 == 0) & (D["run"] > 0))) for k, l in G.items()}; ok = g["nine"]["balanced"] >= GATE; json.dump(dict(g, passed=ok), open(OUT / "gate.json", "w"), indent=1); say("gate", round(g["nine"]["balanced"], 4), "passed" if ok else "STOPPED")
        if not ok: sys.exit(1)
        si = sh.SPLIT["development"]; sp = load("shin", si); S = gather_shin(si, sp); out, L, per = analyse(D, S); say("tests 1 and 3"); m, scale = live_model(ids, parts); del parts
        with mp.get_context("spawn").Pool(WORKERS) as pool: streams = dict(zip(si, pool.map(replay, [(m, [r["x"] for r in q]) for q in sp], chunksize=1)))
        out["test4"], per4 = steering(S, streams, scale); out |= dict(gate=g, evidence_scale=scale, provenance=dict(config_sha256=ro.sha("configs/shin_v1.json"), seconds=round(time.time() - t0)))
        np.savez_compressed(OUT / "predictions.npz", **{k.replace("|", "__"): v for k, v in L.items()}, **{f"trial__{k}": S[k] for k in ("who", "run", "trial", "y", "use", "times", "code", "result", "lost")}); np.savez_compressed(OUT / "streams.npz", **{f"{p}_{r}_{k}": v for p, q in streams.items() for r, e in enumerate(q) for k, v in zip(("end", "hand"), e)}); json.dump(dict(accuracy=per, steering={str(k): v for k, v in per4.items()}), open(OUT / "per_person.json", "w")); json.dump(out, open(OUT / "summary.json", "w"), indent=1); say("done")
    else: sys.exit(__doc__)
