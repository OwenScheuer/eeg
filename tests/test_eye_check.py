"""Synthetic data only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pytest
import eeg_baseline as eb, eye_check as ec

CUES = [640 + i * 800 for i in range(12)]
def person(rng, eye=0., eye_power=0., move=0., spread=.35):
    """One recording. eye: signed slow glance. eye_power: fast eye activity stronger for left. move: opposite-side quieting of a 10 Hz rhythm.
    Eye sources reach the central electrodes and movement sources reach the forehead, both with fixed weights."""
    n = CUES[-1] + 800; x = rng.normal(size=(64, n)) * 3; y = rng.permutation([0, 1] * 6); ix = {c: i for i, c in enumerate(eb.CHANNELS)}
    e = np.zeros(n); mv = rng.normal(size=(2, n)); mv = np.stack([np.convolve(m, np.sin(2*np.pi*10*np.arange(48)/160) * np.hanning(48), "same") for m in mv]) * 2
    for c, l in zip(CUES, y):
        e[c + 40:c + 440] += eye * (1 if l else -1); e[c:c + 480] += eye_power * (3 if l == 0 else .5) * rng.normal(size=480)
        mv[1 - l, c:c + 480] *= 1 - move
    for p, q, w in (("Af7", "Af8", 1.), ("F7", "F8", 1.2), ("Fp1", "Fp2", .5)): x[ix[p]] -= w * e; x[ix[q]] += w * e
    for p, w in (("Fc3", -.3), ("C3", -.25), ("Cp3", -.15), ("Fc4", .3), ("C4", .25), ("Cp4", .15)): x[ix[p]] += w * e
    for k, (a, b, c, f1, f2) in enumerate((("Fc3", "C3", "Cp3", "Af3", "Fp1"), ("Fc4", "C4", "Cp4", "Af4", "Fp2"))):
        for ch, w in ((a, .8), (b, 1), (c, .8), (f1, spread), (f2, spread)): x[ix[ch]] += w * mv[k] * 3
    return x, CUES, y

def study(n=14, seed=0, **kw):
    rng = np.random.default_rng(seed); parts = [ec.features_of([person(rng, **kw)], step=1) for _ in range(n)]
    ids = [f"P{i:02d}" for i in range(n)]; d = ec.assemble(ids, parts); return d, [ids[i::5] for i in range(5)]
def score(d, folds, *a): X = ec.fold_inputs(d, folds, *a); p = ec.cv(X, d["y"], d["who"], folds); return np.mean([v["balanced"] for v in eb.person_scores(d["y"], p, d["who"], 2).values()])

def test_eye_model_finds_signed_glances():
    d, f = study(eye=8.); p = ec.cv_lda(d["eye"], d["y"], d["who"], f); assert (p == d["y"]).mean() > .85
def test_eye_model_is_at_chance_on_noise():
    r = []
    for s in range(6): d, f = study(seed=s); r.append((ec.cv_lda(d["eye"], d["y"], d["who"], f) == d["y"]).mean())
    assert abs(np.mean(r) - .5) < .06
def test_cleaning_removes_eye_activity_from_movement_electrodes():
    d, f = study(eye_power=12.); assert score(d, f, "motor8", None) > .75; assert abs(score(d, f, "motor8", "eye") - .5) < .12
def test_cleaning_keeps_movement_signal():
    d, f = study(move=.7); a, b = score(d, f, "motor8", None), score(d, f, "motor8", "eye"); assert a > .8 and b > a - .08
def test_reverse_cleaning_removes_spread_but_not_eyes():
    d, f = study(move=.8, spread=.8); assert score(d, f, "front8", None) > .7; assert score(d, f, "front8", "move") < .62
    d, f = study(eye_power=12.); assert score(d, f, "front8", "move") > .75
def test_covariance_shortcut_equals_cleaning_the_recording():
    rng = np.random.default_rng(1); x, cues, _ = person(rng, eye=5.); d, f = study(n=5, eye=5.); T = ec.cleaner(d, np.ones(len(d["ids"]), bool), "eye")
    a = eb.window_covariances(T @ (x - x.mean(0)), cues, "post", eb.BANDS); b = ec.apply(T, eb.window_covariances(x, cues, "post", eb.BANDS), eb.LAYOUTS["motor8"])
    assert np.allclose(eb.to_layout(a, "motor8"), b, rtol=1e-6)
def test_uncleaned_input_matches_the_baseline_code():
    d, f = study(n=5); assert np.allclose(ec.fold_inputs(d, f, "motor8", None)[0], eb.to_layout(d["post"], "motor8"))
def test_cleaning_weights_ignore_the_tested_people():
    d, f = study(n=5); use = np.array([i not in f[0] for i in d["ids"]]); a = ec.cleaner(d, use, "eye"); d["broad"] = d["broad"].copy(); d["broad"][~use] *= np.random.default_rng(0).normal(size=(64, 64)); assert np.array_equal(a, ec.cleaner(d, use, "eye"))
def test_eye_electrodes_are_never_model_inputs_after_cleaning():
    for name in ("motor8", "unicorn", "no_eye58"): assert not set(ec.LAY[name]) & {"Af7", "Af8", "F7", "F8", "Fp1", "Fp2"}
def test_paired_interval():
    a = np.linspace(.4, .8, 83); r = ec.paired(a - .02, a); assert abs(r["change"] + .02) < 1e-9 and r["ci95"][0] <= -.02 + 1e-9 <= r["ci95"][1] + 2e-9
