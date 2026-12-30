"""Synthetic data only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts")); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pytest
import personalize as pz, run_calibration as rc
from test_personalize import people

H = np.array([f"P{i:02d}" for i in range(6)]); NS = rc.AMOUNTS
same = lambda a, b: np.array_equal(a, b, equal_nan=True)
held = lambda d: np.isin(d["who"], H)
flip = lambda X, i: np.where(i[:, None, None, None], X[:, :, ::-1, ::-1] * 2, X)       # a different, still valid covariance
def used(d, n):
    m = np.zeros(len(d["y"]), bool)
    for p in np.unique(d["who"]): m[rc.pairs(d, p, n)] = True
    return m
def acc(d, p): i = (p >= 0) & (d["trial"] % 2 == 0); return (p[i] == d["y"][i]).mean()
@pytest.fixture(scope="module")
def base(): d = people(20, strength=1.2, mix=.4); return d, rc.run_fold(d, H)

def test_amounts_are_the_last_complete_pairs_before_recording_3():
    d = people(2); at = lambda n: [(d["run"][i], d["trial"][i]) for i in rc.pairs(d, "P01", n)]
    assert at(0) == [] and at(2) == [(1, 10), (1, 11), (1, 12), (1, 13)] and at(7) == [(1, t) for t in range(14)] and at(14) == [(r, t) for r in (0, 1) for t in range(14)]
    assert all(d["who"][rc.pairs(d, "P01", 14)] == "P01") and NS == [0, 2, 4, 7, 14]
def test_only_recording_3_of_tested_people_is_scored(base):
    d, a = base; assert all(np.array_equal(p >= 0, held(d) & (d["run"] == 2)) for p in a["pred"].values()) and len(a["pred"]) == 4 * len(NS)
def test_recording_3_never_reaches_the_calibration(base):
    """Changing later trials leaves every earlier guess alone; frozen models do not react to any other trial."""
    d, a = base; t = held(d) & (d["run"] == 2); y = np.where(t, 1 - d["y"], d["y"]); b = rc.run_fold({**d, "X": flip(d["X"], t & (d["trial"] != 6)), "y": y}, H); assert a["pulls"] == b["pulls"]
    for k in a["logit"]:
        if "live" not in k: i = t & (d["trial"] == 6); assert np.array_equal(a["logit"][k][i], b["logit"][k][i]), k
def test_live_alignment_uses_only_earlier_complete_pairs(base):
    d, a = base; t = held(d) & (d["run"] == 2); b = rc.run_fold({**d, "X": flip(d["X"], t & (d["trial"] >= 6))}, H); c = rc.run_fold({**d, "X": flip(d["X"], t & (d["trial"] == 6))}, H)
    for n in NS:
        for k in (f"free_live:{n}", f"label_live:{n}"):
            i = t & (d["trial"] < 6); assert np.array_equal(a["logit"][k][i], b["logit"][k][i]); i = t & (d["trial"] == 7); assert np.array_equal(a["logit"][k][i], c["logit"][k][i]); i = t & (d["trial"] == 8); assert not np.array_equal(a["logit"][k][i], c["logit"][k][i])
def test_unused_trials_have_no_effect(base):
    d, a = base
    for n in NS:
        t = held(d) & (d["run"] < 2) & ~used(d, n); b = rc.run_fold({**d, "X": flip(d["X"], t), "y": np.where(t, 1 - d["y"], d["y"])}, H)
        for k in a["logit"]:
            if k.endswith(f":{n}"): assert same(a["logit"][k], b["logit"][k]), k
def test_calibration_labels_reach_only_the_labelled_curve(base):
    d, a = base; t = held(d) & (d["run"] < 2); b = rc.run_fold({**d, "y": np.where(t, 1 - d["y"], d["y"])}, H)
    for n in NS: assert same(a["logit"][f"free:{n}"], b["logit"][f"free:{n}"]); assert same(a["logit"][f"label:{n}"], b["logit"][f"label:{n}"]) == (n == 0)
def test_zero_amount_is_the_same_for_both_curves(base):
    d, a = base; assert same(a["logit"]["free:0"], a["logit"]["label:0"])
def test_settings_and_population_never_use_the_tested_people(base):
    d, a = base; t = held(d); e = {**d, "X": flip(d["X"], t), "y": np.where(t, 1 - d["y"], d["y"])}; train = np.setdiff1d(np.unique(d["who"]), H); assert np.array_equal(rc.choose(d, train)[1], rc.choose(e, train)[1])
    for x, z in zip(rc.population(d, train)[2], rc.population(e, train)[2]): assert np.array_equal(x.numpy(), z.numpy())
def test_population_model_is_the_standard_aligned_lda():
    d = people(12); train = np.unique(d["who"])[4:]; pz_lda = pz.population(d, train, 1, .003, 30)[1]
    for x, z in zip(rc.population(d, train)[2], pz_lda): assert np.array_equal(x.numpy(), z.numpy())
def test_labels_help_when_people_really_differ_and_scrambled_labels_do_not():
    d = people(26, strength=1.8, flip=True); a = rc.run_fold(d, H, shuffles=10); p = a["pred"]; assert acc(d, p["label:14"]) > .75 and acc(d, p["label:14"]) > acc(d, p["free:14"]) + .15
    assert np.mean([acc(d, q) for q in a["scrambled"][14]]) < acc(d, p["label:14"]) - .15 and set(a["scrambled"]) == {2, 4, 7, 14}
def test_wearing_it_helps_when_people_differ_in_gain():
    r = []
    for s in range(4): d = people(24, seed=s, strength=.9, mix=.8); p = rc.run_fold(d, H)["pred"]; r.append(acc(d, p["free:14"]) - acc(d, p["free:0"]))
    assert np.mean(r) > .03
def test_noise_scores_about_half():
    r = []
    for s in range(6): d = people(20, seed=s, strength=0); r.append([acc(d, q) for q in rc.run_fold(d, H)["pred"].values()])
    assert np.abs(np.mean(r, 0) - .5).max() < .1
def test_decision_needs_all_three_conditions():
    f = lambda lo, e, c: rc.decide(dict(change=.03, ci95=[lo, .05]), dict(change=e), dict(change=c))["labels_worth_it"]
    assert f(.01, -.01, .01) and not f(-.001, 0, .01) and not f(.01, -.03, .01) and not f(.01, 0, 0)
