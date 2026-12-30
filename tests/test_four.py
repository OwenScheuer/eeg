"""scripts/run_four.py on made-up data only."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import numpy as np, pytest
import eeg_baseline as eb, eye_check as ec, personalize as pz, run_openbmi as ro, run_fair as rf, run_live as rl, run_calibration as rc, live, openbmi as ob, run_four as r4
r0 = np.random.default_rng
@pytest.fixture(autouse=True)
def armed(monkeypatch):
    for m, k, v in ((ro, "COMMON", r4.COMMON), (ro, "PIPES", r4.PIPES), (ro, "inputs", r4.inputs), (pz, "SUB", r4.SUB)): monkeypatch.setattr(m, k, v)
def person(seed, ys, where, names, fs=160, strength=.6):
    """Plain noise with a shared part; the named electrodes opposite the imagined hand quieten."""
    out = []; up = [c.upper() for c in names]
    for s, y in enumerate(ys):
        r = r0([seed, s]); cues = 3 * fs + np.arange(len(y)) * 7 * fs; x = r.normal(size=(len(names), cues[-1] + 5 * fs)) * 8 + r.normal(size=(1, cues[-1] + 5 * fs)) * 20
        for c, l in zip(cues, y):
            for L, R in where: x[up.index((R, L)[l]), c:c + 4 * fs] *= 1 - strength
        out.append(dict(x=x, cues=cues, y=np.array(y), fs=fs, names=names, emg=r.normal(size=(4, x.shape[1]))))
    return out
def paired(seed): f = r0([78, seed]).integers(0, 2, 45); return [[int(v if j % 2 == 0 else 1 - f[i + j - 1]) for j, v in enumerate(f[i:i + 15])] for i in (0, 15, 30)]
def world(where, people=8):
    ids = [f"L{i:02d}" for i in range(people)]; o = [r0([77, i]).permutation(np.arange(40) % 2) for i in range(people)]; a = [r4.person_openbmi(person(i, [o[0], o[0] if i % 2 else o[1 + i // 2]], where, ob.CHANNELS, 320)) for i in range(people)]
    b = [r4.person_physionet([(q["x"], q["cues"], list(q["y"])) for q in person(100 + i, paired(i), where, eb.CHANNELS)]) for i in range(people)]
    D = dict(openbmi=ro.gather("openbmi", a, ids), physionet=ro.gather("physionet", b, [f"S{i:03d}" for i in range(people)])); D["physionet"]["broad64"] = np.stack([q["broad64"] for q in b]); return D
ROWS = [("C3", "C4"), ("CP3", "CP4"), ("FC3", "FC4")]
@pytest.fixture(scope="module")
def W():
    with pytest.MonkeyPatch.context() as m: m.setattr(ro, "COMMON", r4.COMMON); return world(ROWS)
@pytest.fixture(scope="module")
def front():
    with pytest.MonkeyPatch.context() as m: m.setattr(ro, "COMMON", r4.COMMON); return world(ROWS[2:])
def guess(D, s, pipe, how):
    d = D[s]; p = np.full(len(d["y"]), -1)
    for k in range(4): h = d["ids"][k::4]; t, q = ro.predict_fold(D, s, h, pipe, how); p[t] = q
    return p
score = lambda D, s, p: np.mean([v["balanced"] for v in ro.people_scores(D[s], p).values()])

def test_the_sets_are_the_approved_ones():
    assert r4.SETS["four"] == (["C3", "C4", "CP3", "CP4"], "EARL") and r4.SETS["backup"] == (["C3", "Cz", "C4", "Pz"], "EARL") and r4.SETS["three"][0] == ["C3", "Cz", "C4"] and [c.upper() for c in eb.LAYOUTS["motor8"]] == [c.upper() for c in r4.SETS["eight"][0]] and r4.SETS["eight"][1] is None
    assert (r4.FLOOR, r4.MARGIN, r4.EYE_COST, ro.WIDEN) == (.6, .05, .03, 1.5) and r4.MAIN == ("four", "backup")
def test_mixing_by_hand():
    x = r0(1).normal(size=(len(r4.COMMON), 50)); i = r4.COMMON.index; assert np.allclose(r4.mix("four", None) @ x, x[[i(c) for c in ("C3", "C4", "CP3", "CP4")]] - x[i("EARL")]) and np.allclose(r4.mix("backup_right", None) @ x, x[[i(c) for c in ("C3", "Cz", "C4", "Pz")]] - x[i("EARR")]); v = x[:8]; assert np.allclose(r4.mix("eight", None) @ x, v - v.mean(0))
    for n in r4.SETS: assert np.allclose(r4.mix(n, None).sum(1), 0)
def test_features_do_not_depend_on_the_recording_reference(W):
    """Covariances from the pipeline equal those worked out straight from the raw signal."""
    q = person(100, paired(0), ROWS, eb.CHANNELS)[0]; up = [c.upper() for c in eb.CHANNELS]; x = q["x"]; y = x[[up.index(c) for c in ("C3", "C4", "CP3", "CP4")]] - x[up.index("T9")]; C = ro.covariances(y, q["cues"], 160, (.5, 2.5)); C /= np.trace(C, axis1=-2, axis2=-1)[..., None, None]
    assert np.allclose(r4.inputs(W["physionet"], "four", np.eye(len(r4.COMMON)))[:15], C, atol=1e-9)
    q = person(0, [W["openbmi"]["y"][:40]], ROWS, ob.CHANNELS, 320)[0]; ix = ob.CHANNELS.index; y = q["x"][[ix(c) for c in ("C3", "Cz", "C4", "Pz")]] - q["x"][ix("TP9")]; C = ro.covariances(y, q["cues"], 320, (.5, 2.5)); C /= np.trace(C, axis1=-2, axis2=-1)[..., None, None]; assert np.allclose(r4.inputs(W["openbmi"], "backup", np.eye(len(r4.COMMON)))[:40], C, atol=1e-9)
def test_eye_removal_clears_the_eye_signals_from_every_set(W):
    d = W["physionet"]; M = ro.cleaner(d, d["ids"], "eye"); R = np.zeros((3, len(r4.COMMON))); C = d["broad"].mean(0)
    for k, (a, b) in enumerate(ro.PAIRS["eye"]): R[k, r4.COMMON.index(a)], R[k, r4.COMMON.index(b)] = 1, -1
    for n in r4.SETS: A = r4.mix(n, None) @ M; assert np.abs(A @ C @ R.T).max() < 1e-10 * np.abs(C).max() + 1e-12 and np.abs(A.sum(1)).max() < 1e-8
def test_signal_everywhere_is_found_by_four_and_eight_but_not_before_the_cue(W):
    for s, h in (("physionet", "same"), ("openbmi", "transfer")): assert all(score(W, s, guess(W, s, n, h)) > .85 for n in ("eight", "eight_ear", "four", "backup")) and .3 < score(W, s, guess(W, s, "four_precue", h)) < .7
def test_a_signal_the_four_cannot_reach_shows_as_a_loss(front):
    for s, h in (("physionet", "same"), ("openbmi", "transfer")): assert score(front, s, guess(front, s, "eight", h)) > .85 and score(front, s, guess(front, s, "four", h)) < .68
def test_practice_uses_earlier_recordings_only_and_matches_the_locked_code(W, monkeypatch):
    d = W["physionet"]; r4.DATA.clear(); r4.DATA.update(W); ids = list(d["ids"]); monkeypatch.setattr(eb, "make_folds", lambda: [ids[:2], ids[2:]]); monkeypatch.setattr(rc, "INNER", 2); monkeypatch.setattr(rc, "AMOUNTS", [0, 14]); _, test, r, _ = r4.practice(("four", 0))
    assert set(r) == {f"four{t}:{m}:{q}" for t in ("", "_eyeclean") for m in ("free", "label") for q in (0, 14)}; assert all(((p >= 0) == (test & (d["trial"] >= 30))).all() for p in r.values())
    late = np.isin(d["who"], ids[:2]) & (d["trial"] >= 30); flip = d["y"].copy(); flip[late] = 1 - flip[late]; r4.DATA["physionet"] = d | dict(y=flip); r2 = r4.practice(("four", 0))[2]; assert all((r[k] == r2[k]).all() for k in r)
def test_steering_mix_matches_the_locked_one_and_stays_inside_its_sensors(W):
    r4.DATA.clear(); r4.DATA.update(W); d = W["physionet"]; held = d["ids"][:2]; train = np.setdiff1d(d["ids"], held)
    for pipe, kind in (("motor8", None), ("motor8_eyeclean", "eye")): assert np.allclose(r4.live_mix("eight", train, kind), rl.mixer(dict(broad=d["broad64"], ids=d["ids"]), pipe, held))
    A = r4.live_mix("four", train, None); assert {c for c, v in zip(r4.SUB, np.abs(A).max(0)) if v > 0} == {"C3", "C4", "Cp3", "Cp4", "T9"}
def test_steering_never_uses_the_tested_people(monkeypatch):
    from test_live import recordings
    ids = [f"S{i:03d}" for i in range(8)]; extra = lambda x, s: np.stack([dict(zip([c for c in r4.SUB if c not in ("T9", "T10")], x)).get(c, r0([5, s]).normal(size=x.shape[1]) * 5) for c in r4.SUB]); base = [c for c in eb.CHANNELS if c in {*eb.LAYOUTS["motor8"], *eb.LAYOUTS["unicorn"], *ec.six("eye")}]; import test_live; monkeypatch.setattr(test_live, "NAMES", base)
    recs = {p: [(extra(x, i), a, b, c) for x, a, b, c in recordings(i)] for i, p in enumerate(ids)}; r4.DATA.clear(); r4.DATA["physionet"] = dict(ids=np.array(ids), broad64=np.stack([np.eye(64)] * 8)); monkeypatch.setattr(eb, "make_folds", lambda: [ids[:2], ids[2:]]); monkeypatch.setattr(rl, "signals", lambda people: recs); monkeypatch.setattr(rl, "GRID", rl.GRID[::60])
    fits = []; real = rl.fit; monkeypatch.setattr(rl, "fit", lambda W, people, *a: (fits.append(set(people)), real(W, people, *a))[1]); _, out, s = r4.steer(("backup", 0)); assert set(out) == {"backup", "backup_eyeclean"} and set(out["backup"]) == set(ids[:2]) and not any(f & set(ids[:2]) for f in fits)
    good = [rl.score(g["ends"], g["on"], *recs[p][r][1:]) for p in ids[:2] for r, g in enumerate(out["backup"][p])]; hand = np.concatenate([np.where(recs[p][r][3][1::2] == 2, 1, -1) for p in ids[:2] for r in range(3)]); first = np.concatenate([g["first"] for g in good]); assert (first == hand).mean() > .3 > (first == -hand).mean()
def test_the_rule_needs_every_line_in_both_datasets():
    def case(score=.65, wide=(-.03, .02), eye=0., pre=.45, p=.5, only=None):
        T, C, O = {}, {}, {}
        for s, h in (("physionet", "same"), ("openbmi", "transfer")):
            z = only in (None, s); k = f"{s}|four|{h}"; T[k] = dict(balanced=score if z else .65); T[f"{s}|four_precue|{h}"] = dict(wide=[pre if z else .45, .6]); C[f"{k} minus eight"] = dict(wide=wide if z else (-.03, .02)); C[f"{k} eyes removed"] = dict(change=eye if z else 0.); O[f"openbmi|four_precue|transfer"] = dict(p=p)
        return r4.verdict(T, C, O, "four")
    assert case()["enough"] and case(score=.6)["enough"]
    for s in ("physionet", "openbmi"): assert case(score=.59, only=s)["outcome"] == "not proven" and case(wide=(-.051, .01), only=s)["outcome"] == "not proven" and case(wide=(-.08, -.01), only=s)["outcome"] == "worse" and not case(eye=-.03, only=s)["enough"]
    assert not case(pre=.51, only="physionet")["enough"] and not case(p=.04)["enough"]
def test_no_holdout_person_is_listed():
    assert not set(r4.PEOPLE["openbmi"]) & set(ob.SPLIT["holdout"]) and not set(r4.PEOPLE["physionet"]) & set(eb.SPLIT["holdout"]) and len(r4.PEOPLE["openbmi"]) == 43 and len(r4.PEOPLE["physionet"]) == 83
    with pytest.raises(PermissionError): r4.load_openbmi(ob.SPLIT["holdout"][0])
def test_eye_removal_is_really_applied_to_the_model_inputs(W):
    d = W["physionet"]; M = ro.cleaner(d, d["ids"], "eye"); X = r4.inputs(d, "four_eyeclean", M); A = r4.mix("four", None) @ M; Y = A @ d["post"] @ A.T; assert np.allclose(X, Y / np.trace(Y, axis1=-2, axis2=-1)[..., None, None]) and not np.allclose(X, r4.inputs(d, "four", np.eye(len(r4.COMMON))), atol=1e-6)
def test_scoring_handles_every_answer_the_run_makes(W, monkeypatch):
    monkeypatch.setattr(eb, "make_folds", lambda: [list(W["physionet"]["ids"][k::4]) for k in range(4)]); monkeypatch.setattr(rf, "N_ORDERS", 20); D = W; P = {f"{s}|{p}|{h}": D[s]["y"].copy() for s, h in (("physionet", "same"), ("openbmi", "transfer")) for p in r4.PIPES} | {f"openbmi|{p}|alone": D["openbmi"]["y"].copy() for p in ("eight", "four", "backup", "eye", "muscle")}
    P["openbmi|muscle|alone"] = P["openbmi|muscle|alone"].copy(); P["openbmi|muscle|alone"][::3] ^= 1; P["openbmi|eye|alone"][::3] ^= 1; P["physionet|four|same"][::2] ^= 1; out, _ = r4.answers(D, P); assert out["changes"]["physionet|four|same minus eight"]["change"] < -.2 and out["changes"]["openbmi|four|transfer minus eight"]["change"] == 0 and "openbmi|four|alone minus eight" in out["changes"] and out["verdict"]["four"]["outcome"] == "worse"
def test_people_with_one_hand_only_are_left_out_of_test_2(W):
    d = W["physionet"]; y = d["y"].copy(); w = d["ids"][0]; y[(d["who"] == w) & (d["trial"] >= 30) & d["use"]] = 1; P = {f"{n}{t}:{m}:{q}": y.copy() for n in r4.PRACTICE for t in ("", "_eyeclean") for m in ("free", "label") for q in rc.AMOUNTS}; out, per = r4.practised(dict(physionet=d | dict(y=y)), P); assert w not in per["four:free:0"] and all(v["balanced"] == 1 for v in out["tables"].values())
