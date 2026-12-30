"""Synthetic data only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pytest
import eeg_baseline as eb, eye_check as ec, personalize as pz

pz.EPOCHS, pz.SEEDS = [30, 100], 2      # smaller, for speed
def people(n=20, seed=0, strength=1., flip=False, mix=0., bands=6):
    """Covariances with a left/right power difference on two channels. flip: half the people have it reversed. mix: a random gain pattern per person."""
    r = np.random.default_rng(seed); X, y, who, run, tr = [], [], [], [], []; A0 = np.eye(8) - 1 / 8
    for p in range(n):
        G = np.diag(np.exp(mix * r.normal(size=8))); s = -1 if flip and p % 2 else 1
        for k in range(3):
            for t in range(15):
                l = int(r.integers(2)) if t % 2 == 0 else 1 - y[-1]; g = np.ones(8); g[2] += strength * s * (l - .5); g[4] -= strength * s * (l - .5)
                S = r.normal(size=(bands, 8, 40)) * g[None, :, None]; C = A0 @ G @ (S @ S.transpose(0, 2, 1)) @ G @ A0
                X.append(C / np.trace(C, axis1=1, axis2=2)[:, None, None]); y.append(l); who.append(f"P{p:02d}"); run.append(k); tr.append(t)
    return dict(X=np.stack(X), y=np.array(y), who=np.array(who), run=np.array(run), trial=np.array(tr))
def result(d, n_held=5): held = np.unique(d["who"])[:n_held]; return pz.run_fold(d, held, seed=1), held
def acc(d, p): i = (p >= 0) & (d["run"] > 0) & (d["trial"] % 2 == 0); return (p[i] == d["y"][i]).mean()

def test_alignment_uses_only_earlier_complete_pairs():
    d = people(3); pop = d["X"].mean(0); a = pz.align(d, pop); i = 15 + 7    # run 2, trial index 7 (second of its pair)
    X = d["X"].copy(); X[i - 1:45] = X[i - 1:45][:, ::-1] * 3; b = pz.align({**d, "X": X}, pop)
    assert np.array_equal(a[:i - 1], b[:i - 1]); W = pz.reference(d, pop), pz.reference({**d, "X": X}, pop)
    assert np.array_equal(W[0][i], W[1][i]) and np.array_equal(W[0][i - 1], W[1][i - 1]) and not np.array_equal(W[0][i + 1], W[1][i + 1])
def test_alignment_never_mixes_people():
    d = people(3); pop = np.eye(8)[None].repeat(6, 0); X = d["X"].copy(); X[d["who"] == "P01"] *= 5; assert np.array_equal(pz.align(d, pop)[d["who"] != "P01"], pz.align({**d, "X": X}, pop)[d["who"] != "P01"])
def test_tested_peoples_later_labels_change_nothing():
    d = people(); a, h = result(d); t = np.isin(d["who"], h) & (d["run"] > 0); y = d["y"].copy(); y[t] = 1 - y[t]; b = pz.run_fold({**d, "y": y}, h, seed=1)
    for k in a["pred"]:
        if k != "mlp_pers30": assert np.array_equal(a["pred"][k], b["pred"][k]), k
def test_scoring_recordings_never_reach_calibration():
    d = people(); a, h = result(d); t = np.isin(d["who"], h) & (d["run"] == 2); X = d["X"].copy(); X[t] = X[t][:, :, ::-1, ::-1]; b = pz.run_fold({**d, "X": X}, h, seed=1); k = d["run"] < 2
    for n in a["pred"]: assert np.array_equal(a["pred"][n][k], b["pred"][n][k]), n
def test_calibration_labels_only_affect_personalized_models():
    d = people(); a, h = result(d); t = np.isin(d["who"], h) & (d["run"] == 0); y = d["y"].copy(); y[t] = 1 - y[t]; b = pz.run_fold({**d, "y": y}, h, seed=1)
    for k in ("base", "align", "mlp"): assert np.array_equal(a["pred"][k], b["pred"][k])
    assert not np.array_equal(a["pred"]["own"], b["pred"]["own"])
def test_baseline_matches_the_locked_code():
    d = people(); a, h = result(d); f = d["trial"] % 2 == 0; e = eb.cross_validate(d["X"], d["y"], d["who"], [list(h)], 2, train=f, test=f); i = e >= 0; assert np.array_equal(a["pred"]["base"][i], e[i])
def test_finds_a_planted_personal_difference():
    d = people(24, strength=1.6, flip=True); a, _ = result(d, 8); p = a["pred"]; assert acc(d, p["mlp_pers"]) > .75 and acc(d, p["mlp_pers"]) > acc(d, p["mlp"]) + .15
def test_all_models_find_a_shared_signal():
    d = people(strength=1.2); a, _ = result(d); assert min(acc(d, a["pred"][k]) for k in pz.MODELS) > .7
def test_alignment_helps_when_people_differ_in_gain():
    r = []
    for s in range(3): d = people(24, seed=s, strength=.9, mix=.8); a, _ = result(d, 8); r.append(acc(d, a["pred"]["align"]) - acc(d, a["pred"]["base"]))
    assert np.mean(r) > .03
def test_noise_scores_about_half():
    r = {k: [] for k in pz.MODELS}
    for s in range(4):
        d = people(seed=s, strength=0); a, _ = result(d, 8); [r[k].append(acc(d, a["pred"][k])) for k in r]
    for k, v in r.items(): assert abs(np.mean(v) - .5) < .08, k
def test_shuffled_calibration_labels_remove_the_personal_gain():
    d = people(24, strength=1.6, flip=True); h = np.unique(d["who"])[:8]; a = pz.run_fold(d, h, seed=1, shuffles=20); t = [acc(d, q) for q in a["shuffled"]]; assert np.mean(t) < .6 < acc(d, a["pred"]["mlp_pers"])
def test_population_model_ignores_the_tested_people():
    d = people(); h = np.unique(d["who"])[:5]; train = np.setdiff1d(np.unique(d["who"]), h); X = d["X"].copy(); X[np.isin(d["who"], h)] *= np.linspace(.5, 2, 8)[:, None]
    a, b = (pz.population({**d, "X": x}, train, 1, .003, 30) for x in (d["X"], X)); k = np.isin(d["who"], train); assert np.array_equal(a[0][k], b[0][k])
    for p, q in zip(a[1] + a[2][30], b[1] + b[2][30]): assert np.array_equal(p.numpy(), q.numpy())
