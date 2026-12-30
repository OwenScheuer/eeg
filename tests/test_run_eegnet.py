"""Synthetic data only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pytest, torch
import eeg_baseline as eb, personalize as pz, run_eegnet as re

re.SEEDS, re.INNER_SEEDS, re.EPOCHS, re.PULL, re.BATCH = 2, 1, [3, 8], [1, 1000], 32
SET = dict(dropout=.25, epochs=12, pull=1)
def people(n=15, seed=0, strength=1.5, flip=False):
    """A 12 Hz rhythm on sensors 2 and 4 whose strength depends on the hand. flip: half the people have it reversed."""
    r = np.random.default_rng(seed); s, y, who, run, tr = [], [], [], [], []; t = np.arange(320) / 160
    for p in range(n):
        q = -1 if flip and p % 2 else 1
        for k in range(3):
            for j in range(15):
                l = int(r.integers(2)) if j % 2 == 0 else 1 - y[-1]; x = r.normal(size=(8, 320))
                for c, z in ((2, 1), (4, -1)): x[c] += (1.5 + q * z * strength * (l - .5)) * np.sin(2 * np.pi * 12 * t + r.uniform(0, 6.3))
                s.append(x - x.mean(0)); y.append(l); who.append(f"P{p:02d}"); run.append(k); tr.append(j)
    return dict(signal=np.stack(s).astype(np.float32), y=np.array(y), who=np.array(who), run=np.array(run), trial=np.array(tr))
H = np.array([f"P{i:02d}" for i in range(4)])
def acc(d, p): i = (p >= 0) & (d["run"] > 0) & (d["trial"] % 2 == 0); return (p[i] == d["y"][i]).mean()
same = lambda A, B: all(torch.equal(A[j][k], B[j][k]) for j in (0, 1) for k in A[j])

def test_signal_alignment_equals_the_standard_alignment():
    d = people(4); s = d["signal"].astype(float); C = s @ s.transpose(0, 2, 1) / 320; X = (C / np.trace(C, axis1=1, axis2=2)[:, None, None])[:, None]; tr = np.unique(d["who"])[1:]; Z = re.network_input(d, tr).numpy().astype(float)
    assert np.allclose(Z @ Z.transpose(0, 2, 1) / 320, pz.align({**d, "X": X}, X[np.isin(d["who"], tr)].mean(0))[:, 0], atol=1e-4)
def test_input_uses_no_later_trials_and_no_tested_people():
    d = people(5); tr = np.array(["P02", "P03", "P04"]); a = re.network_input(d, tr); s = d["signal"].copy(); s[22:45] = s[22:45][:, ::-1] * 2; b = re.network_input({**d, "signal": s}, tr)
    assert torch.equal(a[:22], b[:22]) and torch.equal(a[45:], b[45:]) and not torch.equal(a[22:45], b[22:45])
def test_later_labels_and_signals_of_tested_people_change_nothing_earlier():
    d = people(); a, M = re.final(d, H, SET, 1); t = np.isin(d["who"], H); y = d["y"].copy(); i = t & (d["run"] > 0); y[i] = 1 - y[i]; s = d["signal"].copy(); i = t & (d["run"] == 2); s[i] = s[i][:, ::-1] * 3
    b, N = re.final({**d, "y": y, "signal": s}, H, SET, 1); assert same(M, N); k = d["run"] < 2
    for m in a: assert np.array_equal(a[m][k], b[m][k])
def test_calibration_labels_reach_only_the_fine_tuned_model():
    d = people(); X = re.network_input(d, np.setdiff1d(np.unique(d["who"]), H)); a, M = re.final(d, H, SET, 1); t = np.isin(d["who"], H) & (d["run"] == 0); y = d["y"].copy(); y[t] = 1 - y[t]; b, N = re.final({**d, "y": y}, H, SET, 1)
    assert same(M, N) and np.array_equal(a["eegnet"], b["eegnet"]); i = np.isin(d["who"], H); assert not np.allclose(re.tuned_logits(M, X, d, H, [1])[0, i], re.tuned_logits(M, X, d, H, [1], y)[0, i])
def test_choosing_settings_never_uses_the_tested_people():
    d = people(); t = np.isin(d["who"], H); s = d["signal"].copy(); s[t] = s[t][:, ::-1] * 2; y = d["y"].copy(); y[t] = 1 - y[t]; e = {**d, "signal": s, "y": y}; (g, M), (h, N) = re.try_population(d, H, 0, 1), re.try_population(e, H, 0, 1)
    assert np.array_equal(g, h) and same(M[8], N[8]) and np.array_equal(re.try_pulls(d, H, 0, M, 0, 8), re.try_pulls(e, H, 0, N, 0, 8))
def test_a_very_strong_pull_keeps_the_population_model():
    d = people(8); tr = np.setdiff1d(np.unique(d["who"]), H); X = re.network_input(d, tr); M = re.train_population(X, d, tr, [.25], 2, [4], 1)[4]; i = np.isin(d["who"], H); a, b = re.logits(M, X[i]).mean(0), re.tuned_logits(M, X, d, H, [1e7])[0, i]; assert np.abs(a - b).max() < .05 * np.abs(a).max() + 1e-3
def test_finds_a_shared_signal():
    d = people(strength=2.); a, _ = re.final(d, H, SET, 1); assert acc(d, a["eegnet"]) > .8
def test_noise_scores_about_half():
    r = [[acc(d, v) for v in re.final(d, H, SET, s)[0].values()] for s in range(5) for d in [people(seed=s, strength=0)]]; assert np.abs(np.mean(r, 0) - .5).max() < .08
def test_fine_tuning_finds_a_personal_difference_and_scrambled_labels_do_not():
    d = people(17, strength=2.5, flip=True); a, M = re.final(d, H, SET, 1); assert acc(d, a["eegnet_ft"]) > .7 and acc(d, a["eegnet_ft"]) > acc(d, a["eegnet"]) + .1
    assert np.mean([acc(d, re.scrambled(d, H, SET, M, r)) for r in range(12)]) < acc(d, a["eegnet_ft"]) - .08
