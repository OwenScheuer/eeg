"""Live replay with aligned LDA (docs/LIVE_REPLAY_PLAN.md). Development people only.
Every tested person is streamed, block by block, through live.Pipeline with a model that never saw them. Labels are used only to train on other people and to score afterwards."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, itertools, json, multiprocessing as mp, sys, tempfile, time
import numpy as np
from scipy.signal import resample_poly
import eeg_baseline as eb, eye_check as ec, personalize as pz, run_calibration as rc, live
from audit_physionet_quality import DATA, read_edf

ROOT = eb.ROOT; CFG = ROOT / "configs/live_v1.json"; OUT = ROOT / "results/live_v1"
HALF = [.125, .25, .5, 1.]; MOVE = HAND = [0, .1, .2, .35, .5, .75, 1, 1.5, 2, 3, 4]     # smoothing and thresholds, chosen inside the training people
GRID = [dict(half_life=a, move=b, hand=c) for a, b, c in itertools.product(HALF, MOVE, HAND)]
LIMIT_FA, AIM_FA, INNER = 2., 1.5, 3          # allowed false activations per minute of rest; stricter aim while choosing, because new people differ
TRAIN_ENDS = [400, 480, 560, 640]             # training windows end this many samples after a period starts, so they lie wholly inside it and skip its first 1/2 s
MAIN = "motor8"; PIPES = {"motor8": ("motor8", None), "motor8_eyeclean": ("motor8", "eye"), "unicorn": ("unicorn", None), "unicorn_eyeclean": ("unicorn", "eye")}
BLOCK_SIZES = [8, 3, 21, 1, 40, 13]; LOST = 30, 40   # uneven blocks everywhere; robustness test loses 40 samples every 30 s

# ---------- data ----------
def load(person):
    """[(signal of the needed sensors, period starts, period ends, codes 0 rest 1 left 2 right)] per recording."""
    out = []
    for (x, cues, lab), r in zip(eb.load_person(person), eb.RUNS):          # load_person refuses anyone outside the development list
        ann = read_edf(DATA / person / f"{person}R{r:02d}.edf")[2]; a = np.array([round(o * eb.FS) for o, _, _ in ann]); b = np.minimum(np.append(a[1:], a[-1] + round(ann[-1][1] * eb.FS)), x.shape[1]); code = np.array([int(c[1]) for *_, c in ann])
        assert (code[::2] == 0).all() and list(a[1::2]) == list(cues) and list(code[1::2] - 1) == list(lab) and len(a) == 30; out.append((x[[eb.CHANNELS.index(c) for c in pz.SUB]], a, b, code))
    return out
def one(p): return load(p), pz.one(p)
def mixer(D, pipe, held):
    layout, kind = PIPES[pipe]; names = eb.LAYOUTS[layout]; n = len(names); M = ec.cleaner(dict(broad=D["broad"]), ~np.isin(D["ids"], held), kind) if kind else np.eye(64)
    return (np.eye(n) - 1 / n) @ M[np.ix_([eb.CHANNELS.index(c) for c in names], [eb.CHANNELS.index(c) for c in pz.SUB])]

# ---------- a person's windows, computed with the live signal code ----------
def windows(A, x):
    """All windows of one recording: (end samples, covariances)."""
    r = list(live.Signal(A)(x, 0)); return np.array([e for e, _ in r]), np.stack([C for _, C in r])
def earlier(Cs):
    """For every window of a person, in order: the sum and count of windows that ended before it began. Matches live.Decoder."""
    S, N, total, n = [], [], np.zeros(Cs[0].shape[1:]), 0
    for C in Cs:
        c = np.concatenate([np.zeros((1, *C.shape[1:])), np.cumsum(C, 0)]); i = np.maximum(np.arange(len(C)) - live.SPAN + 1, 0); S.append(total + c[i]); N.append(n + i); total = total + c[-1]; n += len(C)
    return S, N
def training_rows(ends, a, code):
    """[(window, code, trial number)] for one recording. Trials and the rests before them share a number."""
    return [(int(np.searchsorted(ends, s + k)), int(c), j // 2) for j, (s, c) in enumerate(zip(a, code)) for k in TRAIN_ENDS if s + k <= ends[-1]]
def person_windows(A, recs, full):
    """Everything about a training person (or, with full, also all windows, to stream them)."""
    E, C = zip(*(windows(A, r[0]) for r in recs)); S, N = earlier(C); rows = [(r, w, c, t) for r, rec in enumerate(recs) for w, c, t in training_rows(E[r], rec[1], rec[3])]
    d = dict(X=np.stack([C[r][w] for r, w, *_ in rows]), S=np.stack([S[r][w] for r, w, *_ in rows]), n=np.array([N[r][w] for r, w, *_ in rows]), code=np.array([c for *_, c, _ in rows]), trial=np.array([t for *_, t in rows]), sum=sum(c.sum(0) for c in C), count=sum(map(len, C)))
    if full: d.update(E=E, C=C)
    return d
ref = lambda pop, S, n: (live.PRIOR * pop + S / live.SPAN) / (live.PRIOR + np.asarray(n) / live.SPAN)[:, None, None, None]

# ---------- models ----------
def fit(W, people, names, A):
    """Two LDAs on the people in `people` only. Hand: first-of-pair trials. Rest or movement: all periods."""
    pop = np.mean([W[p]["sum"] / W[p]["count"] for p in people], 0); X = np.concatenate([rc.whiten(W[p]["X"], ref(pop, W[p]["S"], W[p]["n"])) for p in people]); code, trial = (np.concatenate([W[p][k] for p in people]) for k in ("code", "trial")); who = np.repeat(people, [len(W[p]["n"]) for p in people])
    keep = ("F", "mu", "sd", "coef", "bias"); need = np.abs(A).max(0) > 0; move = eb.fit(X, (code > 0).astype(int), who, 2, np.ones(len(code), bool)); hand = eb.fit(X, np.where(code == 2, 1, 0), who, 2, (code > 0) & (trial % 2 == 0)); return dict(names=[c for c, k in zip(names, need) if k], A=A[:, need], pop=pop, move={k: move[k] for k in keep}, hand={k: hand[k] for k in keep})
def evidence(W, m):
    """The live decoder's two numbers for every window of a person, per recording."""
    out = []
    for C, S, N in zip(W["C"], *earlier(W["C"])): X = rc.whiten(C, ref(m["pop"], S, N)); out.append((live.readout(m["move"], X), live.readout(m["hand"], X)))
    return out

# ---------- scoring: the only place that looks at what the person was doing ----------
def score(ends, on, a, b, code):
    """on: updates x anything, -1 left, 1 right, 0 off. An activation is a switch-on. Trial outcome: first activation during the trial (0 none). Rest: number of activations; after: those within 2 s of a trial ending, which may be late rather than false."""
    before = np.concatenate([np.zeros_like(on[:1]), on[:-1]]); new = np.where(on != before, on, 0); first, late, false, after, seconds = [], [], [], [], []
    for s, e, c in zip(a, b, code):
        i, j = np.searchsorted(ends, [s, e]); z = new[i:j]
        if c == 0: false.append((z != 0).sum(0)); after.append((z[ends[i:j] < s + 2 * live.FS] != 0).sum(0) * (s > 0)); seconds.append((e - s) / live.FS); continue
        k = (z != 0).argmax(0); hit = (z != 0).any(0); first.append(np.where(hit, np.take_along_axis(z, k[None], 0)[0], 0)); late.append(np.where(hit, (ends[np.minimum(i + k, len(ends) - 1)] - s) / live.FS, np.nan))
    return dict(first=np.stack(first), delay=np.stack(late), false=np.stack(false), after=np.stack(after), rest_seconds=np.array(seconds))
def lead(first, hand):
    """Correct minus wrong activations per trial, left and right counting equally. hand: -1 or 1 per trial."""
    return np.mean([(np.sign(first[hand == h]) * h).mean(0) for h in (-1, 1)], 0)
def choose(E, recs):
    """E: {person: evidence}. Best lead on first-of-pair trials among settings with at most AIM_FA false activations per minute; otherwise the quietest."""
    G = {k: np.array([g[k] for g in GRID], float)[None] for k in ("half_life", "move", "hand")}; jobs = [(p, r) for p in E for r in range(3)]; T = max(len(E[p][r][0]) for p, r in jobs); pad = lambda v: np.concatenate([v, np.zeros(T - len(v))]); L = [np.stack([pad(E[p][r][q]) for p, r in jobs], 1)[..., None] for q in (0, 1)]; s = live.fresh((len(jobs), len(GRID))); on = np.zeros((T, len(jobs), len(GRID)), np.int8)
    for t in range(T): s, _ = live.decide(s, L[0][t], L[1][t], G); on[t] = s["on"]
    R = {}
    for i, (p, r) in enumerate(jobs): n = len(E[p][r][0]); R.setdefault(p, []).append(score(live.WIN + live.HOP * np.arange(n), on[:n, i].astype(int), *recs[p][r][1:]))
    hand = {p: np.concatenate([np.where(recs[p][r][3][1::2] == 2, 1, -1)[::2] for r in range(3)]) for p in E}; gain = np.mean([lead(np.concatenate([x["first"][::2] for x in R[p]]), hand[p]) for p in E], 0); false = np.mean([sum(x["false"].sum(0) for x in R[p]) / sum(x["rest_seconds"].sum() for x in R[p]) * 60 for p in E], 0)
    ok = false <= AIM_FA; k = int(np.where(ok, gain, -np.inf).argmax()) if ok.any() else int(false.argmin()); return GRID[k], dict(lead=float(gain[k]), false_per_minute=float(false[k]), allowed=int(ok.sum()))

# ---------- running people through the real pipeline ----------
def stream(model, recs, fs=eb.FS, lost=False):
    """One person, all recordings in order, through live.Pipeline exactly as a headset would deliver them. Returns updates per recording on a fixed grid."""
    P = live.Pipeline(model); out = []
    for x, *_ in recs:
        P.new_stream(); n = (x.shape[1] - live.WIN) // live.HOP + 1; g = dict(on=np.zeros(n, int), shown=np.full(n, live.UNCERTAIN), move=np.zeros(n), hand=np.zeros(n)); seen = np.zeros(n, bool); t = []
        y = x if fs == eb.FS else resample_poly(x, 25, 16, axis=1); gaps = [(int(s * fs), int(s * fs) + LOST[1]) for s in range(LOST[0], int(y.shape[1] / fs), LOST[0])] if lost else ()
        for b in live.ReplaySource(y, pz.SUB, fs, BLOCK_SIZES, gaps):
            t0 = time.perf_counter(); u = P.push(b); t += [(time.perf_counter() - t0) / len(u)] * len(u) if u else []
            for v in u:
                k = -((live.WIN - v["end"]) // live.HOP)          # after lost samples, round to the next update, never an earlier one
                if 0 <= k < n: seen[k] = True; [g[q].__setitem__(k, v[q]) for q in g]
        out.append({**g, "seen": seen, "ends": live.WIN + live.HOP * np.arange(n), "ms": np.array(t) * 1000})
    return out
def aligned_without_times(d, folds_held, W, recs):
    """Today's trial-based model with one change: alignment comes from all past windows instead of past trials."""
    train = np.setdiff1d(np.unique(d["who"]), folds_held); pop = np.mean([W[p]["sum"] / W[p]["count"] for p in train], 0); S, n = [], []
    for p in dict.fromkeys(d["who"]):
        full = np.append(0, np.cumsum([len(c) for c in W[p]["C"]])); C = np.concatenate(W[p]["C"]); c = np.concatenate([np.zeros((1, *C.shape[1:])), np.cumsum(C, 0)])
        for r in range(3):
            for s in recs[p][r][1][1::2]: k = full[r] + np.searchsorted(W[p]["E"][r], s + eb.WINDOWS["post"][0], "right"); S.append(c[k]); n.append(k)     # windows that ended before the trial window begins
    X = rc.whiten(d["X"], ref(pop, np.stack(S), np.array(n))); held = np.isin(d["who"], folds_held); out = np.full(len(held), -1); out[held] = eb.predict(eb.fit(X, d["y"], d["who"], 2, ~held & (d["trial"] % 2 == 0)), X[held]); return out

G = {}
def share(D, tmp): pz.D.update(D); G.update(tmp=tmp)
def signals(people): return {p: [tuple(z[f"{r}_{k}"] for k in "xabc") for r in range(3)] for p in people for z in [np.load(f"{G['tmp']}/{p}.npz")]}
def job(a):
    kind, pipe, k, folds, settings = a; D = pz.D; held = np.array(folds[k]); ids = list(D["ids"]); train = np.setdiff1d(ids, held); recs = signals(ids); A = mixer(D, pipe, held); r = {}; main = pipe == MAIN
    W = {p: person_windows(A, recs[p], main) for p in ids}
    if main:
        r["without_times"] = aligned_without_times(rc.data(MAIN, held), held, W, recs)
        E = {}
        for j in range(INNER): new = train[j::INNER]; m = fit(W, np.setdiff1d(train, new), pz.SUB, A); E.update({p: evidence(W[p], m) for p in new})
        settings, r["chosen"] = choose(E, recs)
    m = {**fit(W, train, pz.SUB, A), "settings": settings}; r["model"] = m; r["stream"] = {p: stream(m, recs[p]) for p in held}
    if main: r["same_as_batch"] = max(float(np.abs(np.concatenate([a["move"] for a in r["stream"][p]]) - np.concatenate([e[0] for e in evidence(W[p], m)])).max()) for p in held)
    if kind == "robust": r["headset"] = {p: stream(m, recs[p], 250, True) for p in held}
    return pipe, k, r

# ---------- results ----------
def summarise(streams, recs, eye):
    """Per person numbers for one set of streams."""
    P = {}
    for p, u in streams.items():
        s = [score(g["ends"], g["on"], *recs[p][r][1:]) for r, g in enumerate(u)]; code = [recs[p][r][3] for r in range(3)]; hand = np.concatenate([np.where(c[1::2] == 2, 1, -1) for c in code]); first = np.concatenate([x["first"] for x in s]); f = np.tile(np.arange(15) % 2 == 0, 3); delay = np.concatenate([x["delay"] for x in s]); rest_min = sum(x["rest_seconds"].sum() for x in s) / 60; good = (first == hand) & f
        inside = [np.isin(np.searchsorted(recs[p][r][1], g["ends"], "right") - 1, np.flatnonzero(recs[p][r][3] == 0)) for r, g in enumerate(u)]; rest = np.concatenate(inside); on = np.concatenate([g["on"] for g in u]); shown = np.concatenate([g["shown"] for g in u]); new = [np.flatnonzero((g["on"] != 0) & (np.append(0, g["on"][:-1]) != g["on"])) for g in u]; lengths = [np.argmax(np.append(g["on"][i:] != g["on"][i], True)) * live.HOP / live.FS for g, q in zip(u, new) for i in q]; hours = sum(len(g["on"]) for g in u) * live.HOP / live.FS / 60
        pre = []
        for r, g in enumerate(u): # control: activations in the 2 s before each first-of-pair cue, scored against the coming hand
            before = np.append(0, g["on"][:-1]); z = np.where(g["on"] != before, g["on"], 0)
            for c, h in zip(recs[p][r][1][1::4], np.where(code[r][1::4] == 2, 1, -1)): i, j = np.searchsorted(g["ends"], [c - 320, c]); w = z[i:j][z[i:j] != 0]; pre.append((h, w[0] if len(w) else 0))
        pre = np.array(pre); e = eye[p]; act = f & (first != 0); ag = ec.agreement((first[act] > 0).astype(int), e[act], (hand[act] > 0).astype(int), np.full(act.sum(), p)) if act.any() else {}
        P[p] = dict(lead=float(lead(first[f], hand[f])), lead_second=float(lead(first[~f], hand[~f])), lead_precue=float(lead(pre[:, 1], pre[:, 0])), correct=[float((first[f & (hand == h)] == h).mean()) for h in (-1, 1)], wrong=[float((first[f & (hand == h)] == -h).mean()) for h in (-1, 1)], false_per_minute=float(sum(x["false"].sum() for x in s) / rest_min), late_per_minute=float(sum(x["after"].sum() for x in s) / rest_min), trial_per_minute=float(sum((x["first"] != 0).sum() for x in s) / (sum((recs[p][r][2][1::2] - recs[p][r][1][1::2]).sum() for r in range(3)) / live.FS / 60)),
            delays=[float(v) for v in delay[good]], rest_on=float((on[rest] != 0).mean()), trial_on=float((on[~rest] != 0).mean()), uncertain=float((shown == live.UNCERTAIN).mean()), shown_rest_in_rest=float((shown[rest] == live.REST).mean()), shown_rest_in_trial=float((shown[~rest] == live.REST).mean()), changes_per_minute=float(sum((np.diff(g["shown"]) != 0).sum() for g in u) / hours), lengths=lengths, agreement=ag.get(p), by_recording=[float(lead(x["first"][::2], np.where(c[1::2] == 2, 1, -1)[::2])) if len(set(c[1::4])) == 2 else None for x, c in zip(s, code)])
    return P
def table(P):
    v = lambda k: np.array([q[k] for q in P.values()]); m = lambda x: dict(mean=float(np.mean(x)), ci95=ec.interval(x), people=len(x)); d = np.concatenate([q["delays"] for q in P.values()]); L = np.concatenate([q["lengths"] for q in P.values()]); ag = [q["agreement"] for q in P.values() if q["agreement"] is not None]
    out = {k: m(v(k)) for k in ("lead", "lead_second", "lead_precue", "false_per_minute", "late_per_minute", "trial_per_minute", "rest_on", "trial_on", "uncertain", "shown_rest_in_rest", "shown_rest_in_trial", "changes_per_minute")}; c, w = v("correct"), v("wrong")
    out.update(correct=m(c.mean(1)), wrong=m(w.mean(1)), correct_left_right=c.mean(0).tolist(), wrong_left_right=w.mean(0).tolist(), people_with_lead=int((v("lead") > 0).sum()), people_within_limit=int((v("false_per_minute") <= LIMIT_FA).sum()), delay_seconds=dict(median=float(np.median(d)) if len(d) else None, middle_half=np.percentile(d, [25, 75]).tolist() if len(d) else None, count=len(d)), activation_seconds=dict(median=float(np.median(L)) if len(L) else None, count=len(L)), agreement=m(ag) if ag else None)
    out["by_recording"] = [float(np.mean([q["by_recording"][r] for q in P.values() if q["by_recording"][r] is not None])) for r in range(3)]; return out
def verdict(main, clean): ok = dict(lead_above_zero=main["lead"]["ci95"][0] > 0, leads_without_eyes=clean["lead"]["mean"] > 0, false_within_limit=main["false_per_minute"]["mean"] <= LIMIT_FA); return dict(**ok, works=all(ok.values()))

sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def settings():
    return dict(name="live_v1", primary="movement-8, first-of-pair trials, all three recordings: correct minus wrong activations per trial. Works only if the whole 95% range is above 0, it is above 0 on average with eye signals removed, and false activations average at most 2 per minute of rest",
        hop=live.HOP, span=live.SPAN, prior=live.PRIOR, dwell=live.DWELL, off_move=live.OFF_MOVE, off_hand=live.OFF_HAND, half_life=HALF, move=MOVE, hand=HAND, limit=LIMIT_FA, aim=AIM_FA, inner=INNER, train_ends=TRAIN_ENDS, pipes=PIPES, blocks=BLOCK_SIZES, lost=LOST, settings_from="chosen per fold on movement-8, reused by every control", folds=eb.make_folds(), seed=eb.SEED,
        code_sha256={p: sha(p) for p in ("scripts/run_live.py", "scripts/live.py", "scripts/run_calibration.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "results/personalize_v1/predictions.csv", "results/eye_check_v1/predictions.csv")})
def main(check=True, load_one=one, workers=5):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn"); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True); R = {}
    with tempfile.TemporaryDirectory() as tmp:
        with ctx.Pool(6) as pool: both = pool.map(load_one, ids, chunksize=2)
        recs = {p: b[0] for p, b in zip(ids, both)}; parts = [b[1] for b in both]
        for p in ids: np.savez(f"{tmp}/{p}.npz", **{f"{r}_{k}": v for r, rec in enumerate(recs[p]) for k, v in zip("xabc", rec)})
        D = dict(ids=ids, post=np.concatenate([p[0] for p in parts]), y=np.concatenate([p[2] for p in parts]), broad=np.stack([p[3] for p in parts]), who=np.repeat(ids, 45), run=np.tile(np.repeat([0, 1, 2], 15), len(ids)), trial=np.tile(np.arange(15), 3 * len(ids))); pz.D.update(D); del both, parts; say("signals")
        with ctx.Pool(workers, share, (D, tmp)) as pool:
            for pipe, k, r in pool.imap_unordered(job, [("robust", MAIN, k, folds, None) for k in range(len(folds))]): R[pipe, k] = r
            say("main"); chosen = [R[MAIN, k]["model"]["settings"] for k in range(len(folds))]
            for pipe, k, r in pool.imap_unordered(job, [("robust" if a == "unicorn" else "", a, k, folds, chosen[k]) for a in PIPES if a != MAIN for k in range(len(folds))]): R[pipe, k] = r
            say("controls")
    n = len(D["y"]); first = D["trial"] % 2 == 0; eye = np.full(n, -1); eye[first] = [int(r["eye_only"]) for r in csv.DictReader(open(ROOT / "results/eye_check_v1/predictions.csv"))]; eyes = {p: eye[D["who"] == p] for p in ids}; per = {}; streams = {}
    for a in PIPES:
        for tag in ("stream", "headset"):
            if tag in R[a, 0]: name = a if tag == "stream" else f"{a}_headset"; streams[name] = {p: R[a, k][tag][p] for k in range(len(folds)) for p in folds[k]}; streams[name] = {p: streams[name][p] for p in ids}; per[name] = summarise(streams[name], recs, eyes)
    T = {a: table(P) for a, P in per.items()}; q = np.full(n, -1)
    for k in range(len(folds)): i = np.isin(D["who"], folds[k]); q[i] = R[MAIN, k]["without_times"][i]
    align = {}
    for tag, runs in (("all", (0, 1, 2)), ("rec1", (0,)), ("later", (1, 2))):
        s = pz.scores(q, runs); align[tag] = dict(without_times=float(np.mean([v["balanced"] for v in s.values()])))
        if check: o = pz.scores(np.array([int(r["motor8:align"]) for r in csv.DictReader(open(ROOT / "results/personalize_v1/predictions.csv"))]), runs); x, y = ([v["balanced"] for v in z.values()] for z in (s, o)); align[tag].update(standard=float(np.mean(y)), change=ec.paired(x, y))
    ms = np.concatenate([g["ms"] for u in streams[MAIN].values() for g in u]); names = [f"{a}_headset" for a in (MAIN, "unicorn")]
    changes = {f"{a}: eyes removed": ec.paired([v["lead"] for v in per[f"{a}_eyeclean"].values()], [v["lead"] for v in per[a].values()]) for a in ("motor8", "unicorn")} | {f"{a}: headset-like stream": ec.paired([v["lead"] for v in per[f"{a}_headset"].values()], [v["lead"] for v in per[a].values()]) for a in ("motor8", "unicorn")}
    out = dict(tables=T, changes=changes, primary=verdict(T["motor8"], T["motor8_eyeclean"]), alignment=align, compute_ms=dict(median=float(np.median(ms)), p99=float(np.percentile(ms, 99)), updates=len(ms)), live_equals_batch=max(R[MAIN, k]["same_as_batch"] for k in range(len(folds))), chosen=chosen, inner=[R[MAIN, k]["chosen"] for k in range(len(folds))], provenance=dict(config_sha256=sha("configs/live_v1.json") if check else "rehearsal", seconds=round(time.time() - t0)))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump(per, open(OUT / "per_person.json", "w"))
    for a, S in streams.items(): np.savez_compressed(OUT / f"updates_{a}.npz", **{f"{p}_{eb.RUNS[r]}_{k}": g[k].astype(np.float32 if k in ("move", "hand") else np.int8) for p, u in S.items() for r, g in enumerate(u) for k in ("on", "shown", "move", "hand")})
    with open(OUT / "periods.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "period", "code", "start", "end"]); w.writerows([p, eb.RUNS[r], j, c, s, e] for p in ids for r in range(3) for j, (s, e, c) in enumerate(zip(*recs[p][r][1:])))
    for a in ("motor8", "unicorn"): np.savez(OUT / f"models_{a}.npz", **{f"{k}/{q}": np.asarray(v) for k in range(len(folds)) for q, v in flat(R[a, k]["model"])})
    say("done"); return out
def flat(m, pre=""):
    for k, v in m.items():
        if isinstance(v, dict): yield from flat(v, f"{pre}{k}.")
        else: yield pre + k, v
def load_model(layout, k):
    m = {}; z = np.load(OUT / f"models_{layout}.npz")
    for q in z.files:
        if q.startswith(f"{k}/"):
            d = m; *path, last = q.split("/")[1].split(".")
            for s in path: d = d.setdefault(s, {})
            d[last] = z[q].tolist() if z[q].ndim == 0 or last == "names" else z[q]
    return m
if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", sha("configs/live_v1.json"))
    else: main()
