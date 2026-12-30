"""Are four electrodes enough? (docs/FOUR_ELECTRODE_PLAN.md). Development people only. Reuses the locked code for features, models, practice and live replay; only the electrodes and the reference change.
Usage: run_four.py features | --lock | run      Four low-priority workers."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, json, multiprocessing as mp, pathlib, sys, tempfile, time
import numpy as np
import eeg_baseline as eb, eye_check as ec, personalize as pz, run_calibration as rc, run_live as rl, live, run_openbmi as ro, run_fair as rf, openbmi as ob

ROOT = eb.ROOT; CFG, OUT = ROOT / "configs/four_v1.json", ROOT / "results/four_v1"; WORKERS, FLOOR, MARGIN, EYE_COST, P_MAX = 4, .60, .05, .03, .05
EIGHT = "FC3 FC4 C3 Cz C4 CP3 CPz CP4".split(); FOUR, BACKUP, THREE = "C3 C4 CP3 CP4".split(), "C3 Cz C4 Pz".split(), "C3 Cz C4".split()
SETS = dict(eight=(EIGHT, None), eight_ear=(EIGHT, "EARL"), four=(FOUR, "EARL"), backup=(BACKUP, "EARL"), three=(THREE, "EARL"), four_right=(FOUR, "EARR"), backup_right=(BACKUP, "EARR"))   # reference None: the set's own average, as before
MAIN, CONTROLLED, PRACTICE = ("four", "backup"), ("eight", "eight_ear", "four", "backup", "three"), ("eight", "eight_ear", "four", "backup")
EARS = dict(openbmi=dict(EARL="TP9", EARR="TP10"), physionet=dict(EARL="T9", EARR="T10"))      # the electrodes nearest the ears stand in for an ear clip
COMMON = EIGHT + "Pz EARL EARR Fp1 Fp2 AF7 AF8 F7 F8".split(); UPPER = [c.upper() for c in eb.CHANNELS]
PIPES = {f"{s}{t}": (s, k, w) for t, k, w, group in (("", None, "post", SETS), ("_eyeclean", "eye", "post", CONTROLLED), ("_precue", None, "pre", CONTROLLED)) for s in group}
SUB = [c for c in eb.CHANNELS if c in {*pz.SUB, "T9", "T10"}]
source = lambda s, c: EARS[s].get(c, c)

def mix(name, index):
    """Sensors to channels: each named electrode minus the reference. index: position of an electrode among the inputs."""
    names, ear = SETS[name]; n = len(names); S = np.zeros((n, len(COMMON) if index is None else 64)); ix = COMMON.index if index is None else index
    for i, c in enumerate(names): S[i, ix(c)] = 1
    if ear is None: return (np.eye(n) - 1 / n) @ S
    S[:, ix(ear)] -= 1; return S
def inputs(d, pipe, M):
    name, _, window = PIPES[pipe]; A = mix(name, None) @ M; X = A @ d[window] @ A.T; return X / np.trace(X, axis1=-2, axis2=-1)[..., None, None]
def arm():
    """Point the locked code at this test's electrodes, in this process only."""
    ro.COMMON, ro.PIPES, ro.inputs, pz.SUB = COMMON, PIPES, inputs, SUB

# ---------- features ----------
def load_openbmi(p): return [ob.load(p, s, "train") for s in ob.SESSIONS]
def person_openbmi(recs):
    out = []
    for r in recs: assert r["names"] == ob.CHANNELS; out.append((*ro.recording(r["x"][[r["names"].index(source("openbmi", c)) for c in COMMON]], r["cues"], r["fs"], r["emg"]), r["y"]))
    n = [len(o[5]) for o in out]; join = lambda j: np.concatenate([o[j] for o in out]); return dict(post=join(0), pre=join(1), eye=join(2), broad=np.mean([o[3] for o in out], 0), muscle=join(4), y=join(5), sitting=np.repeat([0, 1], n), trial=np.concatenate([np.arange(k) for k in n]))
def person_physionet(runs):
    ix = [UPPER.index(source("physionet", c).upper()) for c in COMMON]; g = np.ix_(ix, ix); post, pre, y, broad = [], [], [], 0
    for x, cues, lab in runs:
        x = x - x.mean(0); f = ec.causal(x, ec.BROAD); broad = broad + f @ f.T / f.shape[1]; y += list(lab)
        for w, o in (("post", post), ("pre", pre)): o.append(eb.window_covariances(x, cues, w, eb.BANDS)[..., g[0], g[1]])
    return dict(post=np.concatenate(post), pre=np.concatenate(pre), eye=ec.features_of(runs, step=1)[1], broad=(broad / np.trace(broad))[g], broad64=broad / np.trace(broad), muscle=np.zeros((45, 0)), y=np.array(y), sitting=np.zeros(45, int), trial=np.arange(45))
LOAD = dict(openbmi=load_openbmi, physionet=eb.load_person); MAKE = dict(openbmi=person_openbmi, physionet=person_physionet)
def make(a):
    s, p, folder, load = a; arm(); os.nice(10); f = pathlib.Path(folder) / s / f"{p}.npz"
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f"part_{p}.npz"); np.savez(t, **MAKE[s](load(p))); t.rename(f)
PEOPLE = dict(openbmi=ob.SPLIT["development"], physionet=eb.SPLIT["development"])
def features(folder, load=LOAD):
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for _ in pool.imap_unordered(make, [(s, p, str(folder), load[s]) for s in PEOPLE for p in PEOPLE[s]]): pass
def gather(folder):
    D = {}
    for s, ids in PEOPLE.items(): parts = [dict(np.load(pathlib.Path(folder) / s / f"{p}.npz")) for p in ids]; D[s] = ro.gather(s, parts, ids); s == "physionet" and D[s].update(broad64=np.stack([q["broad64"] for q in parts]))
    return D

# ---------- the three tests, one job at a time ----------
DATA = {}
def share(D, tmp): arm(); os.nice(10); DATA.update(D, orders=rf.orders(D["openbmi"])); rl.G.update(tmp=tmp)
def one_answer(a):
    """Test 1. how: same (PhysioNet, other people), transfer (PhysioNet to OpenBMI), alone (OpenBMI, other people and orders)."""
    s, pipe, how, k = a; held = ro.folds_of(s)[k]
    if how == "alone": p = rf.predict_alone(DATA[s], DATA["orders"], held, pipe); return a, p >= 0, p[p >= 0]
    return a, *ro.predict_fold(DATA, s, held, pipe, how)
def practice(a):
    """Test 2: the locked practice code. The strength is chosen on this set's own training people and reused with eye signals removed."""
    name, k = a; d = DATA["physionet"]; held = np.array(eb.make_folds()[k]); train = np.setdiff1d(d["ids"], held); out, pulls = {}, None
    for t in ("", "_eyeclean"):
        X = inputs(d, name + t, ro.cleaner(d, train, PIPES[name + t][1])); r = rc.run_fold(dict(X=X, y=d["y"], who=d["who"], run=d["trial"] // 15, trial=d["trial"] % 15), held, pulls, 0, k); pulls = r["pulls"]; out |= {f"{name}{t}:{m}": p for m, p in r["pred"].items() if "live" not in m}
    return a, np.isin(d["who"], held), out, pulls
def live_mix(name, train, kind):
    d = DATA["physionet"]; M = ec.cleaner(dict(broad=d["broad64"]), np.isin(d["ids"], train), kind) if kind else np.eye(64); A = mix(name, lambda c: UPPER.index(source("physionet", c).upper())) @ M; keep = [eb.CHANNELS.index(c) for c in SUB]; assert np.abs(np.delete(A, keep, 1)).max() < 1e-12; return A[:, keep]
def steer(a):
    """Test 3: the locked live replay. Thresholds are chosen on this set's own training people and reused with eye signals removed."""
    name, k = a; ids = DATA["physionet"]["ids"]; held = eb.make_folds()[k]; train = np.setdiff1d(ids, held); recs = rl.signals(list(ids)); out = {}; settings = None
    for t, kind in (("", None), ("_eyeclean", "eye")):
        A = live_mix(name, train, kind); W = {p: rl.person_windows(A, recs[p], kind is None) for p in train}
        if kind is None:
            E = {}
            for j in range(rl.INNER): new = train[j::rl.INNER]; m = rl.fit(W, np.setdiff1d(train, new), SUB, A); E.update({p: rl.evidence(W[p], m) for p in new})
            settings, _ = rl.choose(E, recs)
        m = {**rl.fit(W, train, SUB, A), "settings": settings}; out[name + t] = {p: rl.stream(m, recs[p]) for p in held}
    return a, out, settings

# ---------- scores ----------
def diff(a, b): v = np.asarray(a, float) - np.asarray(b, float); return dict(change=float(v.mean()), ci95=ec.interval(v), wide=ro.wide(v), people=len(v))
def verdict(T, C, O, name):
    """The approved rule. 'worse' only if the whole wider range is below zero in either dataset; otherwise a miss means not proven."""
    key = dict(physionet=f"physionet|{name}|same", openbmi=f"openbmi|{name}|transfer"); eye = lambda k: k.replace(f"|{name}|", f"|{name}_eyeclean|"); lines = {}
    for s, k in key.items():
        loss = C[f"{k} minus eight"]; lines[s] = dict(at_least_60=T[k]["balanced"] >= FLOOR, loss_within_5=loss["wide"][0] >= -MARGIN, survives_eye_removal=C[f"{k} eyes removed"]["change"] > -EYE_COST, precue_clean=T[k.replace(f"|{name}|", f"|{name}_precue|")]["wide"][0] <= .5 if s == "physionet" else O[f"openbmi|{name}_precue|transfer"]["p"] > P_MAX)
    ok = all(v for l in lines.values() for v in l.values()); return dict(lines=lines, enough=ok, outcome="enough" if ok else "worse" if any(C[f"{k} minus eight"]["wide"][1] < 0 for k in key.values()) else "not proven")
def answers(D, P):
    per = {k: ro.people_scores(D[k.split("|")[0]], p) for k, p in P.items()}; T = {k: ro.table(v) for k, v in per.items()}; b = lambda k: [v["balanced"] for v in per[k].values()]; C = {}; d = D["openbmi"]; o = rf.orders(d); O = {k: rf.made_up(d, o, p, d["score"]) for k, p in P.items() if k.startswith("openbmi")}
    for k in P:
        s, pipe, how = k.split("|")
        if pipe not in PIPES: continue                          # eyes or muscles alone: no eight to compare with
        name = PIPES[pipe][0]
        if pipe == name and name != "eight": C[f"{k} minus eight"] = diff(b(k), b(f"{s}|eight|{how}")); f"{s}|eight_ear|{how}" in per and name in ("four", "backup", "three") and C.update({f"{k} minus eight_ear": diff(b(k), b(f"{s}|eight_ear|{how}"))})
        if pipe.endswith("_eyeclean"): C[f"{s}|{name}|{how} eyes removed"] = diff(b(k), b(f"{s}|{name}|{how}"))
    lone = {("physionet", "eye"): ec.cv_lda(D["physionet"]["eye"][D["physionet"]["use"]], D["physionet"]["y"][D["physionet"]["use"]], D["physionet"]["who"][D["physionet"]["use"]], eb.make_folds())}; A = {}
    q = np.full(len(D["physionet"]["y"]), -1); q[D["physionet"]["use"]] = lone["physionet", "eye"]; lone["physionet", "eye"] = q
    for x in ("eye", "muscle"): lone["openbmi", x] = P[f"openbmi|{x}|alone"]
    for (s, x), g in lone.items():
        m = D[s]["score"]
        for name in CONTROLLED: v = list(ec.agreement(P[f"{s}|{name}|{'same' if s == 'physionet' else 'transfer'}"][m], g[m], D[s]["y"][m], D[s]["who"][m]).values()); A[f"{s}|{name}|{x}"] = dict(mean=float(np.mean(v)), ci95=ec.interval(v), wide=ro.wide(v), people=len(v))
    return dict(tables=T, changes=C, openbmi=O, agreement=A, verdict={n: verdict(T, C, O, n) for n in MAIN}), per
def practised(D, P):
    d = D["physionet"]; mask = (d["trial"] >= 30) & d["use"]; both = [p for p in d["ids"] if len(set(d["y"][mask & (d["who"] == p)])) == 2]; mask &= np.isin(d["who"], both)      # as in calibration v1: a person needs both hands among the scored trials
    per = {k: {w: v for w, v in ro.people_scores(d, p, mask).items() if w in both} for k, p in P.items()}; b = lambda k: [v["balanced"] for v in per[k].values()]; C = {}
    for n in PRACTICE:
        for q in rc.AMOUNTS[1:]: C[f"{n}: labels minus wearing, {q} pairs"] = diff(b(f"{n}:label:{q}"), b(f"{n}:free:{q}"))
        C[f"{n}: wearing minus nothing"] = diff(b(f"{n}:free:14"), b(f"{n}:free:0")); C[f"{n}: eyes removed"] = diff(b(f"{n}_eyeclean:label:14"), b(f"{n}:label:14")); C[f"{n}: labels minus wearing, eyes removed"] = diff(b(f"{n}_eyeclean:label:14"), b(f"{n}_eyeclean:free:14"))
        if n != "eight": C |= {f"{n} minus eight: {m}": diff(b(f"{n}:{m}"), b(f"eight:{m}")) for m in ("free:0", "free:14", "label:14")}
    return dict(tables={k: ro.table(v) for k, v in per.items()}, changes=C, labels_help={n: C[f"{n}: labels minus wearing, 14 pairs"]["wide"][0] > 0 for n in PRACTICE}), per
def steered(streams, recs, eyes):
    per = {n: rl.summarise({p: S[p] for p in recs}, recs, eyes) for n, S in streams.items()}; T = {n: rl.table(P) for n, P in per.items()}; v = lambda n, q: [np.mean(x[q]) for x in per[n].values()]; C = {}
    for n in PRACTICE:
        for q in ("correct", "wrong", "lead", "false_per_minute"):
            if n != "eight": C[f"{n} minus eight: {q}"] = diff(v(n, q), v("eight", q))
        C[f"{n}: eyes removed, lead"] = diff(v(f"{n}_eyeclean", "lead"), v(n, "lead"))
    return dict(tables=T, wide={n: {q: ro.wide(v(n, q)) for q in ("correct", "wrong", "lead", "lead_precue", "false_per_minute")} for n in per}, changes=C), per

# ---------- running ----------
def same_as_before(D, P1, P2, streams):
    """Our usual eight must give the answers already reported, or nothing here can be trusted."""
    z = np.load(ROOT / "results/fair_v1/predictions.npz"); n = {}
    for s in D: assert all((z[f"{s}__{k}"] == D[s][k]).all() for k in ("who", "y", "trial", "score"))
    for a, b in (("physionet|eight|same", "physionet__move__same"), ("openbmi|eight|transfer", "openbmi__move__transfer"), ("openbmi|eight|alone", "openbmi__move__alone"), ("openbmi|eight_eyeclean|transfer", "openbmi__move_eyeclean__transfer"), ("openbmi|muscle|alone", "openbmi__muscle__alone")): n[a] = int((P1[a] != z[b]).sum())
    old = list(csv.DictReader(open(ROOT / "results/calibration_v1/predictions.csv"))); i = D["physionet"]["trial"] >= 30
    for m in ("free:0", "free:14", "label:14"): n[f"practice {m}"] = int((P2[f"eight:{m}"][i] != np.array([int(r[f"motor8:{m}"]) for r in old])).sum())
    u = np.load(ROOT / "results/live_v1/updates_motor8.npz"); n["live"] = int(sum((g["on"] != u[f"{p}_{eb.RUNS[r]}_on"]).sum() for p, S in streams["eight"].items() for r, g in enumerate(S))); assert not any(n.values()), f"earlier answers not reproduced: {n}"; return n
def main(out=OUT, folder=None, load_live=rl.load, check=True):
    arm(); t0 = time.time(); say = lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True); out = pathlib.Path(out); D = gather(folder or out / "features"); rf.check_distinct(rf.order_table(D["openbmi"])[1]); ids = list(D["physionet"]["ids"]); K = range(eb.N_FOLDS); ctx = mp.get_context("spawn"); P1, P2, streams, chosen, pulls = {}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        with ctx.Pool(WORKERS, share, (D, tmp)) as pool:
            recs = dict(zip(ids, pool.map(load_live, ids, chunksize=2)))
            for p in ids: np.savez(f"{tmp}/{p}.npz", **{f"{r}_{k}": v for r, rec in enumerate(recs[p]) for k, v in zip("xabc", rec)}); recs[p] = [(None, *r[1:]) for r in recs[p]]
            say("signals"); jobs = [(s, pipe, how, k) for s, how in (("physionet", "same"), ("openbmi", "transfer")) for pipe in PIPES for k in K] + [("openbmi", pipe, "alone", k) for pipe in ("eight", "four", "backup", "eye", "muscle") for k in K]
            for (s, pipe, how, _), test, p in pool.imap_unordered(one_answer, jobs): P1.setdefault(f"{s}|{pipe}|{how}", np.full(len(test), -1))[test] = p
            assert all((p >= 0).all() for p in P1.values()); say("test 1")
            for (n, k), test, r, q in pool.imap_unordered(practice, [(n, k) for n in PRACTICE for k in K]):
                pulls[f"{n}|{k}"] = q
                for m, p in r.items(): P2.setdefault(m, np.full(len(test), -1))[test] = p[test]
            say("test 2")
            for (n, k), r, q in pool.imap_unordered(steer, [(n, k) for n in PRACTICE for k in K], chunksize=1):
                chosen[f"{n}|{k}"] = q
                for m, S in r.items(): streams.setdefault(m, {}).update(S)
            say("test 3")
    out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / "streams.npz", **{f"{n}|{p}|{r}": g["on"].astype(np.int8) for n, S in streams.items() for p in ids for r, g in enumerate(S[p])}); json.dump({p: [[np.asarray(v).tolist() for v in r[1:]] for r in recs[p]] for p in ids}, open(out / "periods.json", "w"))
    np.savez_compressed(out / "predictions.npz", **{f"one__{k}": p for k, p in P1.items()}, **{f"two__{k}": p for k, p in P2.items()}, **{f"{s}__{k}": D[s][k] for s in D for k in ("who", "y", "sitting", "trial", "score")}); say("answers saved")
    same = same_as_before(D, P1, P2, streams) if check else None; d = D["physionet"]; eye = np.full(len(d["y"]), -1); eye[d["use"]] = ec.cv_lda(d["eye"][d["use"]], d["y"][d["use"]], d["who"][d["use"]], eb.make_folds()); eyes = {p: eye[d["who"] == p] for p in ids}
    (one, p1), (two, p2), (three, p3) = answers(D, P1), practised(D, P2), steered(streams, recs, eyes); res = dict(test1=one, test2=two, test3=three, chosen=chosen, pulls=pulls, reproduced=same, provenance=dict(config_sha256=ro.sha("configs/four_v1.json") if check else "rehearsal", seconds=round(time.time() - t0)))
    json.dump(dict(test1=p1, test2=p2, test3=p3), open(out / "per_person.json", "w")); (out / "summary.json").write_text(json.dumps(res, indent=1, allow_nan=False)); say("done"); return res
CODE = ["scripts/run_four.py", "docs/FOUR_ELECTRODE_PLAN.md", "scripts/run_fair.py", "scripts/run_openbmi.py", "scripts/run_calibration.py", "scripts/run_live.py", "scripts/live.py", "scripts/openbmi.py", "scripts/personalize.py", "scripts/eye_check.py", "scripts/eeg_baseline.py", "scripts/audit_physionet_quality.py", "configs/openbmi_split.json", "configs/openbmi_sha256.txt", "configs/physionet_split.json", "results/fair_v1/predictions.npz", "results/calibration_v1/predictions.csv", "results/live_v1/updates_motor8.npz"]
def settings(): return json.loads(json.dumps(dict(name="four_v1", plan="docs/FOUR_ELECTRODE_PLAN.md", sets=SETS, ears=EARS, pipes=PIPES, main=MAIN, practice=PRACTICE, floor=FLOOR, margin=MARGIN, eye_cost=EYE_COST, p_max=P_MAX, widen=ro.WIDEN, warmup=ro.WARMUP, made_up_orders=rf.N_ORDERS, prior=pz.PRIOR, amounts=rc.AMOUNTS, pulls=rc.PULL, live=dict(half_life=rl.HALF, move=rl.MOVE, hand=rl.HAND, aim=rl.AIM_FA), seed=eb.SEED, folds={s: ro.folds_of(s) for s in PEOPLE}, code_sha256={p: ro.sha(p) for p in CODE})))
if __name__ == "__main__":
    os.nice(10); what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "features": t = time.time(); features(OUT / "features"); print(f"features {time.time()-t:.0f}s")
    elif what == "--lock": assert not CFG.exists(); CFG.write_text(json.dumps(settings(), indent=1) + "\n"); CFG.chmod(0o444); print("locked", ro.sha("configs/four_v1.json"))
    elif what == "run": assert json.loads(CFG.read_text()) == settings(), "code or settings differ from the locked config"; assert not (OUT / "predictions.npz").exists(), "already run once"; main()
    else: sys.exit(__doc__)
