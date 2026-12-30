"""scripts/run_fair.py on synthetic data only."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import numpy as np, pytest
import eeg_baseline as eb, run_openbmi as ro, run_fair as rf
r0 = np.random.default_rng; IX = ro.COMMON.index

def signal(seed, y, strength=0., drift=0., fs=160, gap=7):
    """Noise. strength: the hand area opposite the imagined side quietens. drift: C3 slowly grows and C4 shrinks over the sitting, whatever the label."""
    r = r0(seed); n = len(y); cues = (np.arange(n) * gap * fs + 3 * fs).astype(int); x = r.normal(size=(22, cues[-1] + 5 * fs)) * r.uniform(5, 20); g = np.exp(drift * np.linspace(-1, 1, x.shape[1])); x[IX("C3")] *= g; x[IX("C4")] /= g
    for c, l in zip(cues, y): x[IX(("C4", "C3")[l]), c:c + 4 * fs] *= 1 - strength
    return x, cues
def person(seed, ys, **k):
    o = [(*ro.recording(*signal([seed, s], y, **k), 160), y) for s, y in enumerate(ys)]; n = [len(y) for y in ys]; c = lambda j: np.concatenate([q[j] for q in o])
    return dict(post=c(0), pre=c(1), eye=c(2), broad=np.mean([q[3] for q in o], 0), muscle=r0(seed).normal(size=(sum(n), 8)), y=c(5), sitting=np.repeat(range(len(n)), n), trial=np.concatenate([np.arange(k) for k in n]))
def order(seed, n): return r0([77, seed]).permutation(np.arange(n) % 2)
def paired(seed, n=45): f = r0([78, seed]).integers(0, 2, n); return np.concatenate([[v if j % 2 == 0 else 1 - f[i + j - 1] for j, v in enumerate(f[i:i + 15])] for i in range(0, n, 15)])
def trending(n): return np.concatenate([r0([79, i]).permutation(np.r_[np.full(k, 1), np.full(n // 4 - k, 0)]) for i, k in enumerate((n // 4 * np.array([.2, .4, .6, .8])).round().astype(int))])
def world(strength, drift=0., n=40, people=8, common=None):
    """OpenBMI-like: everyone has the common order once; half the people have another order in the second sitting."""
    ids = [f"L{i:02d}" for i in range(people)]; c = order(0, n) if common is None else common; seqs = [[c, c if i % 2 else order(1 + i // 2, n)] for i in range(people)]
    return dict(openbmi=ro.gather("openbmi", [person(i, seqs[i], strength=strength, drift=drift) for i in range(people)], ids), physionet=ro.gather("physionet", [person(100 + i, [paired(i)], strength=strength, drift=drift) for i in range(people)], [f"S{i:03d}" for i in range(people)]))
@pytest.fixture(scope="module")
def W(): return world(.6)
@pytest.fixture(scope="module")
def drifting(): return world(0., drift=1., people=10, common=trending(40))   # the shared order leans right later on, as the real one does

def alone(D, pipe="move"):
    d = D["openbmi"]; o = rf.orders(d); p = np.full(len(d["y"]), -1)
    for h in d["ids"]: q = rf.predict_alone(d, o, [h], pipe); p[q >= 0] = q[q >= 0]
    return p
def score(d, p): return np.mean([v["balanced"] for v in ro.people_scores(d, p).values()])

def test_orders_are_found_and_the_common_one_is_zero(W):
    d = W["openbmi"]; o, T = rf.order_table(d); assert o.max() == 4 and all((T[o[i]][d["trial"][i]] == d["y"][i]) for i in range(len(o))); assert (o == 0).sum() == 12 * 40
def test_no_model_ever_trains_on_the_order_or_person_it_scores(W):
    d = W["openbmi"]; o = rf.orders(d); seen = np.zeros(len(o), int)
    for h in d["ids"]:
        for k in np.unique(o[d["who"] == h]): a, b = rf.separated(d, o, [h], k); seen += a; assert a.any() and b.any() and not set(o[a]) & set(o[b]) and h not in d["who"][b]
    assert (seen == 1).all()
def test_the_model_itself_ignores_same_order_labels_and_signals(W):
    """Scrambling everything of the same order in other people must not change a single answer."""
    d = W["openbmi"]; o = rf.orders(d); h = "L01"; e = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in d.items()}; i = (o == 0) & (d["who"] != h); e["y"][i] = 1 - e["y"][i]; e["post"][i] = e["post"][i][::-1] * 3; e["eye"][i] = 99; assert set(o[d["who"] == h]) == {0}
    for pipe in ("move", "eye", "muscle"): assert np.array_equal(rf.predict_alone(d, o, [h], pipe), rf.predict_alone(e, o, [h], pipe))
def test_the_starting_average_comes_from_training_recordings_only(drifting):
    """No real signal here, so any change in the inputs shows. Other people's same-order recordings are replaced by something very different."""
    d = drifting["openbmi"]; o = rf.orders(d); h = "L01"; i = (o == 0) & (d["who"] != h); Q = r0(4).normal(size=(22, 3)); e = d | dict(post=np.where(i[:, None, None, None], 50 * Q @ Q.T, d["post"])); assert np.array_equal(rf.predict_alone(d, o, [h], "move"), rf.predict_alone(e, o, [h], "move"))
def test_the_scored_person_never_shapes_the_model(W):
    d = W["openbmi"]; o = rf.orders(d); e = d | dict(y=np.where(d["who"] == "L02", 1 - d["y"], d["y"])); assert np.array_equal(rf.predict_alone(d, o, ["L02"], "move_eyeclean"), rf.predict_alone(e, o, ["L02"], "move_eyeclean"))
def test_nearly_identical_orders_are_refused():
    a = order(1, 100); b = a.copy(); b[:4] = 1 - b[:4]
    for bad in (b, 1 - a):
        with pytest.raises(AssertionError): rf.check_distinct(np.stack([a, bad]))
    rf.check_distinct(np.stack([a, order(2, 100)]))
def test_planted_brain_signal_is_found_everywhere_but_before_the_cue(W):
    d = W["openbmi"]; o = rf.orders(d); assert score(d, alone(W)) > .75 and rf.made_up(d, o, alone(W), d["score"], 200)["p"] < .02
    for h in ("transfer",): p = ro.predict_fold(W, "openbmi", d["ids"], "move", h)[1]; assert score(d, p) > .75
    assert rf.made_up(d, o, alone(W, "move_precue"), d["score"], 200)["p"] > .01 and score(d, alone(W, "move_precue")) < .68
def test_balanced_matches_the_locked_score(W):
    d = W["openbmi"]; p = r0(1).integers(0, 2, len(d["y"])); m = d["score"]; assert np.isclose(rf.balanced(d["y"][m][None], p[m], d["who"][m])[0], score(d, p))
def test_made_up_orders_are_shared_like_the_real_ones(W):
    """Everyone answering by one common rule is one lucky guess, not many: chance must look wide."""
    d = W["openbmi"]; o = rf.orders(d); rule = order(5, 40)[d["trial"]]; free = r0(2).integers(0, 2, len(o)); spread = lambda p: (lambda r: r["made_up_95"] - r["made_up_mean"])(rf.made_up(d, o, p, d["score"], 400)); assert spread(rule) > 1.8 * spread(free)
def test_drift_fools_the_ordinary_test_but_not_ours(drifting):
    d = drifting["openbmi"]; o = rf.orders(d); T = rf.order_table(d)[1]; naive = np.concatenate([ro.predict_fold(drifting, "openbmi", [h], "move", "same")[1] for h in d["ids"]]); assert T[0][20:].mean() - T[0][:20].mean() > .2
    fair = rf.made_up(d, o, alone(drifting), d["score"], 400); assert score(d, naive) > score(d, alone(drifting)) + .03 and fair["p"] > .05
def test_passes_need_every_line(W):
    """Same predictions in both arms: no gain, so test 1 must not pass, however good the score."""
    D = W; P = {f"{t}|{a}|{h}": D[t]["y"].copy() for t, h in (("physionet", "same"), ("physionet", "both"), ("openbmi", "transfer"), ("openbmi", "alone")) for a in rf.MAIN}; r, _ = rf.results(D, P)
    assert not r["test1"]["passed"] and not r["test1"]["gain_above_zero"] and not r["test1"]["precue_clean"] and r["test2"]["beats_made_up_orders"] and not r["test2"]["precue_clean"] and not r["test2"]["passed"]
    P |= {f"{t}|move_precue|{h}": r0(9).integers(0, 2, len(D[t]["y"])) for t, h in (("physionet", "both"), ("openbmi", "transfer"))}; q = r0(3); y = D["physionet"]["y"]; P["physionet|move|same"] = np.where(q.random(len(y)) < .4, 1 - y, y); r, _ = rf.results(D, P); assert r["test1"]["passed"] and r["test2"]["passed"]
    y = D["openbmi"]["y"]; P["openbmi|move_eyeclean|transfer"] = np.where(q.random(len(y)) < .2, 1 - y, y); r, _ = rf.results(D, P); assert r["test1"]["passed"] and not r["test2"]["passed"]
def test_holdouts_are_not_in_any_list():
    for m in (ro.ob, eb): assert not set(m.SPLIT["development"]) & set(m.SPLIT["holdout"])
