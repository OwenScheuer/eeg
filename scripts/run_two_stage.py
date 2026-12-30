"""Step 2 of the two-stage plan: the full live decoder against live v1 (docs/TWO_STAGE_PLAN.md). Development people only.
Three decoders on the same trials: v1; v1 with the new detector; and that plus the new decision stage. Everyone is streamed through the live code with models that never saw them."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, json, multiprocessing as mp, sys, tempfile, time
import numpy as np
import eeg_baseline as eb, eye_check as ec, live, stages, run_live as rl, run_detector as rd
from audit_physionet_quality import DATA, read_edf

ROOT = eb.ROOT; CFG = ROOT / "configs/two_stage_v1.json"; OUT = ROOT / "results/two_stage_v1"
MAIN = "motor8"; PIPES = {k: rd.PIPES[k] for k in ("motor8", "motor8_eyeclean", "motor8_backclean")}; KINDS = dict(motor8=("v1", "detector", "two_stage"), motor8_eyeclean=("v1", "two_stage"), motor8_backclean=("v1", "two_stage"))
BAR = dict(correct=.25, wrong=.08, missed=.70, false=2., delay=2.5, cleaned=.20)

def load_rest(person):
    """The one-minute eyes-open recording (run 1): signal of the needed sensors."""
    if person not in eb.SPLIT["development"]: raise PermissionError(f"{person} is not a development participant")
    h, x, ann = read_edf(DATA / person / f"{person}R01.edf"); assert [l.rstrip(".") for l in h["label"][:-1]] == eb.CHANNELS and x.shape[1] == h["nrec"] * eb.FS and {c for *_, c in ann} == {"T0"}
    same = np.all(np.diff(x, axis=1) == 0, axis=0); end = x.shape[1]
    while same[end - 2]: end -= 1
    return x[[eb.CHANNELS.index(c) for c in rd.SUB], :end]
def load(person): recs, broad = rd.load(person); return recs, broad, load_rest(person)

def carried(ends, on, a, b, code):
    """Rests in which a hand closed earlier is still closed 2 s later, when the window no longer holds any of the trial. One count per rest. on: updates x anything."""
    out = np.zeros(on.shape[1:], int)
    for s, c in zip(a, code):
        if c == 0 and s > 0: i = np.searchsorted(ends, s); j = np.searchsorted(ends, s + live.WIN); out += (on[max(i - 1, 0):j + 1] != 0).all(0)
    return out

# ---------- choosing settings, inside the training people only ----------
def choose(E, recs, rule=stages, carry=1):
    """rl.choose for either decision rule (rule: stages or live): same settings list, same goal (best correct minus wrong), same limit, but a hand left closed into rest also counts as a false activation."""
    G = {k: np.array([g[k] for g in rl.GRID], float)[None] for k in ("half_life", "move", "hand")}; jobs = [(p, r) for p in E for r in range(3)]; T = max(len(E[p][r][0]) for p, r in jobs); pad = lambda v: np.concatenate([v, np.zeros(T - len(v))]); L = [np.stack([pad(E[p][r][q]) for p, r in jobs], 1)[..., None] for q in (0, 1)]; s = rule.fresh((len(jobs), len(rl.GRID))); on = np.zeros((T, len(jobs), len(rl.GRID)), np.int8)
    for t in range(T): s, _ = rule.decide(s, L[0][t], L[1][t], G); on[t] = s["on"]
    R = {}
    for i, (p, r) in enumerate(jobs): n = len(E[p][r][0]); e, o = live.WIN + live.HOP * np.arange(n), on[:n, i].astype(int); R.setdefault(p, []).append({**rl.score(e, o, *recs[p][r][1:]), "carried": carry * carried(e, o, *recs[p][r][1:])})
    hand = {p: np.concatenate([np.where(recs[p][r][3][1::2] == 2, 1, -1)[::2] for r in range(3)]) for p in E}; gain = np.mean([rl.lead(np.concatenate([x["first"][::2] for x in R[p]]), hand[p]) for p in E], 0); false = np.mean([sum(x["false"].sum(0) + x["carried"] for x in R[p]) / sum(x["rest_seconds"].sum() for x in R[p]) * 60 for p in E], 0)
    ok = false <= rl.AIM_FA; k = int(np.where(ok, gain, -np.inf).argmax()) if ok.any() else int(false.argmin()); return rl.GRID[k], dict(lead=float(gain[k]), false_per_minute=float(false[k]), allowed=int(ok.sum()))

# ---------- running people through the live code ----------
def stream(P, x):
    """One recording through a pipeline that may already have heard others. Returns updates on a fixed grid."""
    P.new_stream(); u = [v for b in live.ReplaySource(x, rd.SUB, eb.FS, rl.BLOCK_SIZES) for v in P.push(b)]; g = {q: np.array([v[q] for v in u]) for q in ("on", "shown", "open", "move", "hand", "end")}; g["ends"] = g.pop("end"); assert np.array_equal(g["ends"], live.WIN + live.HOP * np.arange((x.shape[1] - live.WIN) // live.HOP + 1)); return g
def run_person(model, recs, rest):
    """Tasks in order; the rest minute both on a fresh start, as it was recorded, and after the tasks, when the decoder has settled in."""
    P = stages.Pipeline(model); tasks = [stream(P, r[0]) for r in recs]; return dict(tasks=tasks, rest_warm=stream(P, rest), rest_fresh=stream(stages.Pipeline(model), rest))
def job(a):
    pipe, k, folds, settings = a; D = rd.G["D"]; held = folds[k]; ids = list(D["ids"]); train = np.setdiff1d(ids, held); recs = rd.signals(ids); A = rd.mixer(D, pipe, held); main = pipe == MAIN; info = None
    W = {p: rd.person_windows(A, recs[p]) if main or p in held else {q: v for q, v in rd.person_windows(A, recs[p]).items() if q not in "ECR"} for p in ids}
    if main:
        E = {}
        for j in range(rl.INNER): new = train[j::rl.INNER]; m = rd.fit(W, np.setdiff1d(train, new), rd.SUB, A)[1]; E.update({p: rd.evidence(W[p], [m])[0] for p in new})
        a, ia = choose(E, recs, live); b, ib = choose(E, recs); settings = {**settings, "detector": a, "two_stage": b}; info = dict(detector=ia, two_stage=ib)
    old, new = rd.fit(W, train, rd.SUB, A); models = {n: m for n, m in dict(v1={**old, "settings": settings["v1"], "decision": "v1"}, detector={**new, "settings": settings["detector"], "decision": "v1"}, two_stage={**new, "settings": settings["two_stage"], "decision": "two_stage"}).items() if n in KINDS[pipe]}
    rest = {p: np.load(f"{rd.G['tmp']}/{p}_rest.npy") for p in held}; S = {n: {p: run_person(m, recs[p], rest[p]) for p in held} for n, m in models.items()}
    off = max(float(np.abs(np.concatenate([g["move"] for g in S["two_stage"][p]["tasks"]]) - np.concatenate([e[0] for e in rd.evidence(W[p], [new])[0]])).max()) for p in held); return pipe, k, S, settings, info, off, models["two_stage"]

# ---------- scoring ----------
def outcomes(u, recs):
    """First-of-pair trials, left and right counting equally: how each one ended. The five shares sum to 1."""
    rows = []
    for g, (_, a, b, code) in zip(u, recs):
        first = rl.score(g["ends"], g["on"], a, b, code)["first"]
        for t in range(0, 15, 2):
            i, j = np.searchsorted(g["ends"], [a[2 * t + 1], b[2 * t + 1]]); h = 1 if code[2 * t + 1] == 2 else -1; f = first[t]; rows.append((h, "correct" if f == h else "wrong" if f else "already_on" if i and g["on"][i - 1] else "side_unclear" if g["open"][i:j].any() else "not_detected"))
    return {k: float(np.mean([np.mean([o == k for h, o in rows if h == s]) for s in (-1, 1)])) for k in ("correct", "wrong", "already_on", "side_unclear", "not_detected")}
def timing(u, recs, key, width=80, bins=8):
    """Switch-ons counted by time since the target appeared, and since it disappeared: (counts, seconds observed) per half second."""
    out = np.zeros((2, 2, bins))
    for g, (_, a, b, code) in zip(u, recs):
        new = g["ends"][(g[key] != 0) & (np.append(0, g[key][:-1]) == 0)]
        for s, e, c in zip(a, b, code):
            if c == 0 and s == 0: continue          # nothing disappeared before a recording's first rest
            k = 0 if c else 1; d = new[(new >= s) & (new < e)] - s; out[k, 0] += np.histogram(d, width * np.arange(bins + 1))[0]; out[k, 1] += np.clip((e - s) / width - np.arange(bins), 0, 1) * width / eb.FS
    return out
def activations_per_minute(g): return float(((g["on"] != 0) & (np.append(0, g["on"][:-1]) != g["on"])).sum() / (len(g["on"]) * live.HOP / live.FS / 60))
def summarise(S, recs, eyes):
    P = rl.summarise({p: s["tasks"] for p, s in S.items()}, recs, eyes)
    for p, s in S.items():
        o = outcomes(s["tasks"], recs[p]); held = sum(int(carried(g["ends"], g["on"], *q[1:])) for g, q in zip(s["tasks"], recs[p])); minutes = sum((q[2] - q[1])[q[3] == 0].sum() for q in recs[p]) / live.FS / 60
        P[p].update(switch_ons_in_rest=P[p]["false_per_minute"], false_per_minute=P[p]["false_per_minute"] + held / minutes, long_rest_on=float((s["rest_fresh"]["on"] != 0).mean()), outcomes=o, correct_rate=o["correct"], wrong_rate=o["wrong"], missed=1 - o["correct"] - o["wrong"], long_rest_fresh=activations_per_minute(s["rest_fresh"]), long_rest_warm=activations_per_minute(s["rest_warm"]), openings={k: timing(s["tasks"], recs[p], k).tolist() for k in ("open", "on")})
    return P
def table(P):
    T = rl.table(P); m = lambda x: dict(mean=float(np.mean(x)), ci95=ec.interval(x), people=len(x))
    for k in ("missed", "switch_ons_in_rest", "long_rest_on", "long_rest_fresh", "long_rest_warm"): T[k] = m([q[k] for q in P.values()])
    T["outcomes"] = {k: m([q["outcomes"][k] for q in P.values()]) for k in next(iter(P.values()))["outcomes"]}; T["switch_ons_per_minute"] = {}
    for key in ("open", "on"): c = np.sum([q["openings"][key] for q in P.values()], 0); T["switch_ons_per_minute"][key] = dict(after_target_appears=(c[0, 0] / c[0, 1] * 60).tolist(), after_target_disappears=(c[1, 0] / c[1, 1] * 60).tolist())
    return T
def verdict(T, gain, cleaned, gains, condition2):
    """T: the two-stage table. gain: correct activations against v1. cleaned, gains: the same with eye and with back signals removed."""
    ok = dict(correct=T["correct"]["mean"] >= BAR["correct"], gain_over_v1=gain["clear"], wrong=T["wrong"]["mean"] <= BAR["wrong"], missed=T["missed"]["mean"] <= BAR["missed"], false_activations=T["false_per_minute"]["mean"] <= BAR["false"], latency=T["delay_seconds"]["median"] is not None and T["delay_seconds"]["median"] <= BAR["delay"],
        condition1=all(t["correct"]["mean"] >= BAR["cleaned"] and g["clear"] for t, g in zip(cleaned, gains)), condition2=bool(condition2)); return dict(**ok, passed=all(ok.values()))

def settings():
    return dict(name="two_stage_v1", bar=BAR, rule="two_stage on movement-8, first-of-pair trials, averages over people. Every line must be met. False activations: switch-ons during rest, plus hands still closed 2 s after a trial ended. Gains over v1 need the 95% range, widened 1.5 times, above 0. Condition 1: the same with eye signals removed and with back signals removed, correct at least 0.20. Condition 2: from results/detector_v1",
        kinds=KINDS, pipes=PIPES, dwell=live.DWELL, off_move=live.OFF_MOVE, grid=dict(half_life=rl.HALF, move=rl.MOVE, hand=rl.HAND), aim=rl.AIM_FA, inner=rl.INNER, blocks=rl.BLOCK_SIZES, settings_from="chosen per fold on movement-8 inside the training people, reused by the cleaned versions; v1 keeps its saved settings", folds=eb.make_folds(), seed=eb.SEED,
        code_sha256={p: rl.sha(p) for p in ("scripts/run_two_stage.py", "scripts/stages.py", "scripts/run_detector.py", "scripts/detector.py", "scripts/run_live.py", "scripts/live.py", "scripts/run_calibration.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/physionet_split.json", "configs/live_v1.json", "configs/detector_v1.json", "results/live_v1/summary.json", "results/detector_v1/summary.json", "results/eye_check_v1/predictions.csv")})
def main(check=True, load_one=load, workers=8):
    cfg = json.loads(CFG.read_text()); assert cfg == json.loads(json.dumps(settings())), "code or settings differ from the locked config"
    OUT.mkdir(parents=True); t0 = time.time(); folds, ids = cfg["folds"], eb.SPLIT["development"]; ctx = mp.get_context("spawn"); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True); R = {}
    v1 = json.loads((rl.OUT / "summary.json").read_text())["chosen"]; first = json.loads((rd.OUT / "summary.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        with ctx.Pool(6) as pool: parts = pool.map(load_one, ids, chunksize=2)
        recs = {p: q[0] for p, q in zip(ids, parts)}; D = dict(ids=ids, broad=np.stack([q[1] for q in parts]))
        for p, q in zip(ids, parts): np.savez(f"{tmp}/{p}.npz", **{f"{r}_{k}": v for r, rec in enumerate(q[0]) for k, v in zip("xabc", rec)}); np.save(f"{tmp}/{p}_rest.npy", q[2])
        del parts; say("signals")
        with ctx.Pool(workers, rd.share, (D, tmp)) as pool:
            for pipe, k, *r in pool.imap_unordered(job, [(MAIN, k, folds, dict(v1=v1[k])) for k in range(len(folds))]): R[pipe, k] = r
            say("main")
            for pipe, k, *r in pool.imap_unordered(job, [(a, k, folds, R[MAIN, k][1]) for a in PIPES if a != MAIN for k in range(len(folds))]): R[pipe, k] = r
            say("cleaned")
    eye = {p: np.full(45, -1) for p in ids}
    if check:
        rows = list(csv.DictReader(open(ROOT / "results/eye_check_v1/predictions.csv")))
        for p in ids: eye[p][np.tile(np.arange(15) % 2 == 0, 3)] = [int(r["eye_only"]) for r in rows if r["person"] == p]
    S = {(a, n): {p: R[a, k][0][n][p] for k in range(len(folds)) for p in folds[k]} for a in PIPES for n in KINDS[a]}; S = {q: {p: s[p] for p in ids} for q, s in S.items()}; per = {q: summarise(s, recs, eye) for q, s in S.items()}; T = {q: table(P) for q, P in per.items()}
    diff = lambda a, x, y, m: rd.careful([v[m] for v in per[a, x].values()], [v[m] for v in per[a, y].values()]); measures = ("correct_rate", "wrong_rate", "missed", "lead", "false_per_minute", "rest_on")
    changes = {f"{a}: {x} minus {y}": {m: diff(a, x, y, m) for m in measures} for a in PIPES for x, y in (("detector", "v1"), ("two_stage", "detector"), ("two_stage", "v1")) if {x, y} <= set(KINDS[a])}; clean = [a for a in PIPES if a != MAIN]
    out = dict(verdict=verdict(T[MAIN, "two_stage"], changes[f"{MAIN}: two_stage minus v1"]["correct_rate"], [T[a, "two_stage"] for a in clean], [changes[f"{a}: two_stage minus v1"]["correct_rate"] for a in clean], first["condition2_met"]), tables={f"{a}|{n}": t for (a, n), t in T.items()}, changes=changes, chosen=[R[MAIN, k][1] for k in range(len(folds))], inner=[R[MAIN, k][2] for k in range(len(folds))], live_equals_batch=max(r[3] for r in R.values()))
    if check: z = {a: np.load(rl.OUT / f"updates_{a}.npz") for a in ("motor8", "motor8_eyeclean")}; out["v1_reproduced"] = all(np.array_equal(z[a][f"{p}_{eb.RUNS[r]}_{q}"], S[a, "v1"][p]["tasks"][r][q]) for a in z for p in ids for r in range(3) for q in ("on", "shown"))
    out["provenance"] = dict(config_sha256=rl.sha("configs/two_stage_v1.json") if check else "rehearsal", seconds=round(time.time() - t0)); json.dump(out, open(OUT / "summary.json", "w"), indent=1); json.dump({f"{a}|{n}": P for (a, n), P in per.items()}, open(OUT / "per_person.json", "w"))
    for (a, n), s in S.items(): np.savez_compressed(OUT / f"updates_{a}_{n}.npz", **{f"{p}_{tag}_{k}": g[k].astype(np.float32 if k in ("move", "hand") else np.int8) for p, u in s.items() for tag, g in [*zip(eb.RUNS, u["tasks"]), ("restfresh", u["rest_fresh"]), ("restwarm", u["rest_warm"])] for k in ("on", "shown", "open", "move", "hand")})
    with open(OUT / "periods.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["person", "run", "period", "code", "start", "end"]); w.writerows([p, eb.RUNS[r], j, c, s, e] for p in ids for r in range(3) for j, (s, e, c) in enumerate(zip(*recs[p][r][1:])))
    np.savez(OUT / "models_motor8.npz", **{f"{k}/{q}": np.asarray(v) for k in range(len(folds)) for q, v in rl.flat(R[MAIN, k][4])}); say("done"); return out
def load_model(k):
    m = {}; z = np.load(OUT / "models_motor8.npz")
    for q in z.files:
        if q.startswith(f"{k}/"):
            d = m; *path, last = q.split("/")[1].split(".")
            for s in path: d = d.setdefault(s, {})
            d[last] = z[q].tolist() if z[q].ndim == 0 or last == "names" else z[q]
    return m
if __name__ == "__main__":
    if "--lock" in sys.argv: assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", rl.sha("configs/two_stage_v1.json"))
    else: print(json.dumps(main()["verdict"], indent=1))
