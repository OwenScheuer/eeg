"""Synthetic data only."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import json, numpy as np, pytest
import eeg_baseline as eb, eye_check as ec, personalize as pz, openbmi as ob, run_openbmi as ro
IX = ro.COMMON.index; r0 = np.random.default_rng

def brain(seed, n, fs, gap, strength=.6, side="move", start=3.):
    """Noise, with 8-30 Hz activity over the opposite hand area quietened after each cue."""
    r = r0(seed); y = r.permutation(np.arange(n) % 2); cues = (np.arange(n) * gap * fs + start * fs).astype(int); x = r.normal(size=(22, int(cues[-1] + 5 * fs))) * r.uniform(5, 20); x *= (fs / 160) ** .5
    for c, l in zip(cues, y): e = IX({"move": ("C4", "C3"), "back": ("PO4", "PO3")}[side][l]); x[e, c:c + 4 * fs] *= 1 - strength
    return x, cues, y
def person(seed, n=30, fs=160, sittings=1, **k):
    o = []
    for s in range(sittings): x, c, y = brain([seed, s], n, fs, 7, **k); o.append((*ro.recording(x, c, fs, r0([seed, s, 9]).normal(size=(4, x.shape[1])) if fs == 1000 else None), y))
    return dict(post=np.concatenate([q[0] for q in o]), pre=np.concatenate([q[1] for q in o]), eye=np.concatenate([q[2] for q in o]), broad=np.mean([q[3] for q in o], 0), muscle=np.concatenate([q[4] for q in o]) if fs == 1000 else np.zeros((n * sittings, 0)), y=np.concatenate([q[5] for q in o]), sitting=np.repeat(range(sittings), n), trial=np.tile(np.arange(n), sittings))
@pytest.fixture(scope="module")
def world(): return {"openbmi": ro.gather("openbmi", [person(i, sittings=2) for i in range(6)], [f"L{i:02d}" for i in range(6)]), "physionet": ro.gather("physionet", [person(50 + i, 45) for i in range(6)], [f"S{i:03d}" for i in range(6)])}

def test_holdout_is_refused_before_any_file_is_named():
    assert len(ob.SPLIT["development"]) == 43 and len(ob.SPLIT["holdout"]) == 11 and not set(ob.SPLIT["development"]) & set(ob.SPLIT["holdout"])
    for p in ob.SPLIT["holdout"] + ["S001", "L55"]:
        for f in (lambda: ob.path(p, 1, "MI"), lambda: ob.load(p, 1), lambda: ob.load(p, 2, "artifact")):
            with pytest.raises(PermissionError): f()
def test_split_matches_its_rule_and_folds_keep_people_whole():
    f = ro.folds_of("openbmi"); assert sorted(sum(f, [])) == sorted(ob.SPLIT["development"]) and len(f) == 10; assert ro.folds_of("physionet") == eb.make_folds()
def test_download_list_has_development_people_only():
    names = [l.split()[2] for l in (eb.ROOT / "configs/openbmi_published_sha256.txt").read_text().splitlines()]; assert len(names) == 86 and {f"L{int(n.split('subj')[1][:2]):02d}" for n in names} == set(ob.SPLIT["development"])
def test_filter_and_window_match_the_locked_baseline():
    x, c, _ = brain(1, 6, 160, 7); x -= x.mean(0); assert np.allclose(ro.covariances(x, c, 160, (.5, 2.5)), eb.window_covariances(x, c, "post", eb.BANDS)); assert np.allclose(ro.covariances(x, c, 160, (-2, 0)), eb.window_covariances(x, c, "pre", eb.BANDS))
def test_1000_hz_gives_the_same_answer_as_160_hz():
    t = lambda fs: np.arange(20 * fs) / fs; r = r0(3); w = [(f, r.normal(size=22), r.uniform(0, 6, 22)) for f in (9, 11, 14, 19, 22, 27)]; mk = lambda fs: sum(a[:, None] * np.sin(2 * np.pi * f * t(fs) + p[:, None]) for f, a, p in w)
    a, b = (ro.covariances(mk(fs), [8 * fs, 13 * fs], fs, (.5, 2.5)) for fs in (160, 1000)); assert np.abs(a - b).max() / np.abs(a).max() < .02
def test_later_samples_never_reach_the_pre_cue_window():
    x, c, _ = brain(2, 4, 1000, 7); z = x.copy(); z[:, c[2]:] = 1e4 * r0(0).normal(size=z[:, c[2]:].shape); a, b = (ro.covariances(q, c[:3], 1000, (-2, 0)) for q in (x, z)); assert np.array_equal(a, b)
def test_reference_electrode_cancels(world):
    x, c, _ = brain(4, 5, 160, 7); shift = x + 30 * r0(5).normal(size=x.shape[1]); M = ro.cleaner(world["openbmi"], ["L01", "L02"], "eye"); f = lambda q: ro.inputs(dict(post=ro.covariances(q, c, 160, (.5, 2.5))), "move", M); assert np.allclose(f(x), f(shift), atol=1e-6)
def test_alignment_equals_the_locked_one_on_physionet(world):
    d = world["physionet"]; X = ro.inputs(d, "move", np.eye(22)); old = pz.align(dict(X=X, who=d["who"], run=d["trial"] // 15, trial=d["trial"] % 15), X.mean(0)); assert np.allclose(ro.align(X, d, X.mean(0)), old)
def test_alignment_uses_only_earlier_trials_of_the_same_sitting(world):
    d = world["openbmi"]; X = ro.inputs(d, "move", np.eye(22)); a = ro.align(X, d, X.mean(0)); Y = X.copy(); Y[41:60] = Y[41:60][::-1] * 3; b = ro.align(Y, d, X.mean(0)); assert np.array_equal(a[:41], b[:41]) and np.array_equal(a[60:], b[60:]) and not np.allclose(a[45], b[45])
def test_held_out_people_never_shape_their_own_model(world):
    held = ["L00", "L01"]; t = np.isin(world["openbmi"]["who"], held); flip = np.where(t, 1 - world["openbmi"]["y"], world["openbmi"]["y"])
    for how in ("base", "same", "both"): a, p = ro.predict_fold(world, "openbmi", held, "move_eyeclean", how); _, q = ro.predict_fold(world, "openbmi", held, "move_eyeclean", how, flip); assert np.array_equal(a, t) and np.array_equal(p, q)
def test_transfer_uses_nothing_from_the_new_dataset_but_past_trials(world):
    world = {**world, "openbmi": ro.gather("openbmi", [person(20 + i, sittings=2, strength=.05) for i in range(6)], [f"L{i:02d}" for i in range(6)])}   # faint, so any change in the inputs shows in the answers
    W = {k: dict(v) for k, v in world.items()}; W["openbmi"]["y"] = 1 - W["openbmi"]["y"]; Q = r0(7).normal(size=(22, 3)) * 5; W["openbmi"]["broad"] = np.repeat((Q @ Q.T)[None], 6, 0); a, b = (ro.predict_fold(w, "openbmi", world["openbmi"]["ids"], "move_eyeclean", "transfer")[1] for w in (world, W)); assert np.array_equal(a, b)
def test_scoring_masks(world):
    o, p = world["openbmi"], world["physionet"]; assert o["use"].all() and (o["trial"][o["score"]] >= 15).all() and (p["trial"][p["use"]] % 15 % 2 == 0).all() and p["score"].sum() == 6 * 16
@pytest.mark.parametrize("how", ["base", "same", "transfer", "both"])
def test_planted_brain_signal_is_found_and_not_before_the_cue(world, how):
    for t in ro.SETS:
        def score(pipe): P = np.concatenate([ro.predict_fold(world, t, [h], pipe, how)[1] for h in world[t]["ids"]]); return np.mean([v["balanced"] for v in ro.people_scores(world[t], P).values()])
        assert score("move") > .8 and .3 < score("move_precue") < .7
def test_back_signal_is_seen_by_back_not_front():
    D = {"openbmi": ro.gather("openbmi", [person(80 + i, side="back") for i in range(6)], [f"L{i:02d}" for i in range(6)])}; s = {a: np.mean([v["balanced"] for v in ro.people_scores(D["openbmi"], np.concatenate([ro.predict_fold(D, "openbmi", [h], a, "same")[1] for h in D["openbmi"]["ids"]])).values()]) for a in ("back", "front")}; assert s["back"] > .8 and s["front"] < .7
def test_eye_cleaning_removes_a_side_to_side_signal(world):
    M = ro.cleaner(world["openbmi"], world["openbmi"]["ids"], "eye")
    C = world["openbmi"]["broad"].mean(0); R = np.zeros(22); R[IX("F7")], R[IX("F8")] = 1, -1; assert np.abs(M @ C @ R).max() < 1e-8
def test_muscle_features_see_a_gripping_arm():
    x, c, y = brain(9, 20, 1000, 7); e = r0(1).normal(size=(4, x.shape[1]))
    for k, l in zip(c, y): e[l, k:k + 4000] *= 5
    m = ro.recording(x, c, 1000, e)[4]; assert np.corrcoef(m[:, 0] - m[:, 1], y)[0, 1] < -.9
def test_wide_range_is_one_and_a_half_times_as_wide(): v = r0(0).normal(size=40); a, b = ec.interval(v), ro.wide(v); assert np.isclose(b[1] - b[0], 1.5 * (a[1] - a[0]))
