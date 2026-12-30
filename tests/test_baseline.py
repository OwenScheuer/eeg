"""Checks on synthetic data only. Run: .venv/bin/python -m pytest -q tests"""
import pathlib, sys
import numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import eeg_baseline as eb

FS, CH = 160, eb.CHANNELS
def fake_run(rng, seconds=20): return rng.normal(size=(64, seconds * FS)) * 10

def fake_people(rng, n=30, trials=24, strength=0.0, where=("C3", "C4"), n_ch=64, bands=6):
    """Trial covariances from random signals; class changes the power of two electrodes."""
    X, y, who = [], [], []
    for p in range(n):
        gain = rng.uniform(.3, 3)
        for t in range(trials):
            lab = t % 2; C = []
            for b in range(bands):
                s = rng.normal(size=(n_ch, 200)); s[CH.index(where[lab])] *= 1 + strength
                C.append(gain * s @ s.T / 200)
            X.append(C); y.append(lab); who.append(f"P{p:02d}")
    return np.array(X), np.array(y), np.array(who)

def folds(who, k=5):
    u = sorted(set(who)); return [u[i::k] for i in range(k)]

@pytest.mark.parametrize("person", eb.SPLIT["holdout"] + eb.SPLIT["excluded"])
def test_loader_refuses_holdout_and_excluded_people(person):
    with pytest.raises(PermissionError): eb.load_person(person)

def test_changing_data_after_the_cue_leaves_the_pre_cue_window_unchanged():
    x = fake_run(np.random.default_rng(0)); z = x.copy(); cue = 1600; z[:, cue:] += 500
    a, b = (eb.window_covariances(q, [cue], "pre", eb.BANDS) for q in (x, z))
    assert np.array_equal(a, b)

def test_pre_cue_window_equals_cutting_the_recording_at_the_cue_before_filtering():
    x = fake_run(np.random.default_rng(1)); cue = 1600
    assert np.array_equal(eb.window_covariances(x, [cue], "pre", eb.BANDS), eb.window_covariances(x[:, :cue], [cue], "pre", eb.BANDS))

def test_main_window_uses_nothing_after_2_5_seconds():
    x = fake_run(np.random.default_rng(2)); z = x.copy(); z[:, 1600 + 400:] = 0
    assert np.array_equal(eb.window_covariances(x, [1600], "post", eb.BANDS), eb.window_covariances(z, [1600], "post", eb.BANDS))

def test_small_layout_cannot_see_electrodes_it_lacks():
    x = fake_run(np.random.default_rng(3)); z = x.copy(); z[CH.index("Fp1")] *= 50
    f = lambda q: eb.to_layout(eb.window_covariances(q, [1600], "post", eb.BANDS), "motor8")
    np.testing.assert_allclose(f(x), f(z), rtol=1e-8, atol=1e-10)

def test_scaling_a_persons_amplitude_changes_nothing():
    x = fake_run(np.random.default_rng(4)); f = lambda q: eb.to_layout(eb.window_covariances(q, [1600], "post", eb.BANDS), "all64")
    np.testing.assert_allclose(f(x), f(x * 7), rtol=1e-8, atol=1e-12)

def test_locked_folds_cover_every_development_person_once():
    flat = [p for f in eb.make_folds() for p in f]
    assert sorted(flat) == sorted(eb.SPLIT["development"]) and len(flat) == len(set(flat)) == 83

def test_cross_validation_never_trains_on_a_tested_person(monkeypatch):
    X, y, who = fake_people(np.random.default_rng(5), n=10); seen = []; real = eb.fit
    monkeypatch.setattr(eb, "fit", lambda X, y, w, k, use: seen.append(set(w[use])) or real(X, y, w, k, use))
    F = folds(who); eb.cross_validate(eb.to_layout(X, "all64"), y, who, F, 2)
    assert len(seen) == len(F) and all(not s & set(f) for s, f in zip(seen, F))

def test_finds_a_planted_signal():
    X, y, who = fake_people(np.random.default_rng(6), strength=.35)
    s = eb.person_scores(y, eb.cross_validate(eb.to_layout(X, "motor8"), y, who, folds(who), 2), who, 2)
    assert np.mean([v["balanced"] for v in s.values()]) > .75

def test_scores_about_half_on_noise():
    X, y, who = fake_people(np.random.default_rng(7), n=60)
    s = eb.person_scores(y, eb.cross_validate(eb.to_layout(X, "all64"), y, who, folds(who), 2), who, 2)
    assert abs(np.mean([v["balanced"] for v in s.values()]) - .5) < .05

def test_three_class_model_finds_planted_signals():
    X, y, who = fake_people(np.random.default_rng(8), strength=.5); X2, _, _ = fake_people(np.random.default_rng(9), strength=0)
    X = np.concatenate([X, X2]); y = np.concatenate([y, np.full(len(X2), 2)]); who = np.concatenate([who, who])
    s = eb.person_scores(y, eb.cross_validate(eb.to_layout(X, "motor8"), y, who, folds(who), 3), who, 3)
    assert np.mean([v["balanced"] for v in s.values()]) > .55

def test_people_and_classes_get_equal_total_weight():
    y = np.array([0]*18 + [1]*6 + [0]*12 + [1]*12); who = np.array(["A"]*24 + ["B"]*24); w = eb.weights(y, who)
    assert np.allclose([w[(who == p) & (y == c)].sum() for p in "AB" for c in (0, 1)], .25)

def test_shuffling_keeps_each_persons_class_counts():
    y = np.array([0]*18 + [1]*6 + [0]*12 + [1]*12); who = np.array(["A"]*24 + ["B"]*24); z = eb.shuffle_within(y, who, np.random.default_rng(0))
    assert z[:24].sum() == 6 and z[24:].sum() == 12 and not np.array_equal(z, y)

def test_balanced_accuracy_is_not_fooled_by_uneven_classes():
    y = np.array([0]*18 + [1]*6); s = eb.person_scores(y, np.zeros(24, int), np.array(["A"]*24), 2)
    assert s["A"]["balanced"] == .5 and s["A"]["recall"] == [1.0, 0.0]

def test_pair_shuffle_keeps_the_opposite_rule():
    first = np.tile(np.arange(15) % 2 == 0, 6); who = np.repeat(["A", "B"], 45); rng = np.random.default_rng(0); y = rng.integers(0, 2, 90); i = np.flatnonzero(~first); y[i] = 1 - y[i - 1]
    z = eb.shuffle_pairs(y, who, first, rng)
    assert (z[i] == 1 - z[i - 1]).all() and not np.array_equal(z, y)
    assert all(z[first & (who == p)].sum() == y[first & (who == p)].sum() for p in "AB")

def test_fit_ignores_trials_outside_its_mask():
    X, y, who = fake_people(np.random.default_rng(10), n=8, strength=.3); L = eb.to_layout(X, "motor8"); use = ~np.isin(who, ["P00", "P01"])
    L2 = L.copy(); L2[~use] = np.eye(8) / 8; y2 = np.where(use, y, 1 - y)
    a, b = eb.fit(L, y, who, 2, use), eb.fit(L2, y2, who, 2, use)
    assert np.allclose(a["coef"], b["coef"], rtol=1e-9) and np.allclose(a["mu"], b["mu"], rtol=1e-9)
