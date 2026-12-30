"""Synthetic data only."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts"), str(pathlib.Path(__file__).parent)]
import numpy as np, pytest
import eeg_baseline as eb, live, detector, run_live as rl, run_detector as rd

NAMES = rd.SUB; N8 = eb.LAYOUTS["motor8"]; A = (np.eye(8) - 1 / 8) @ np.stack([[float(s == c) for s in NAMES] for c in N8])
def recordings(seed, common=True):
    """Imagining quiets the rhythm of every movement sensor by the same share, which live v1's scaled input can't see."""
    r = np.random.default_rng(seed); amp = r.uniform(5, 12); out = []
    for _ in range(3):
        a = np.arange(30) * 660; x = r.normal(size=(len(NAMES), 30 * 660)) * .5; hands = []
        for k in range(15): hands.append(int(r.integers(1, 3)) if k % 2 == 0 else 3 - hands[-1])
        code = np.zeros(30, int); code[1::2] = hands; w = r.normal(size=(8, x.shape[1])) * amp
        for s, c in zip(a, code): w[:, s:s + 660] *= .7 if c and common else 1
        for i, c in enumerate(N8): x[NAMES.index(c)] += w[i]
        out.append((x, a, a + 660, code))
    return out
@pytest.fixture(scope="module")
def world():
    recs = {f"P{i:02d}": recordings(i) for i in range(10)}; W = {p: rd.person_windows(A, r) for p, r in recs.items()}; ids = list(recs); return recs, W, ids, rd.fit(W, ids[3:], NAMES, A)

def test_signal_matches_live_v1_and_adds_true_strength(world):
    recs, *_ = world; x = recs["P00"][0][0][:, :3000]; a = list(live.Signal(A)(x, 0)); b = list(detector.Signal(A)(x, 0)); assert all(p[0] == q[0] and np.array_equal(p[1], q[1]) for p, q in zip(a, b, strict=True))
    y = [live.sosfilt(live.butter(4, band, "bandpass", fs=160, output="sos"), A @ x, axis=1, zi=live.sosfilt_zi(live.butter(4, band, "bandpass", fs=160, output="sos"))[:, None, :] * (A @ x)[:, :1][None])[0] for band in eb.BANDS]; assert np.allclose(b[5][2], np.log(sum((q[:, 100:420] ** 2).mean(1) for q in y)))
def test_live_and_offline_agree_across_recordings(world):
    recs, W, _, (old, new) = world; E = rd.evidence(W["P00"], [old, new])
    for m, e in ((old, E[0]), (new, E[1])):
        D = detector.Decoder(m)
        for r, (x, *_) in enumerate(recs["P00"]): D.new_stream(); u = np.array([D(C, s) for _, C, s in detector.Signal(m["A"])(x[[NAMES.index(c) for c in m["names"]]], 0)]); assert np.allclose(u, np.stack(e[r], 1), atol=1e-7)
def test_history_leaves_out_overlapping_windows_and_keeps_30_seconds():
    s = [np.arange(400.)[:, None] ** 2, np.arange(400., 700)[:, None] ** 2]; _, N = rl.earlier([np.zeros((len(q), 1, 1, 1)) for q in s]); r = rd.relative(s, N); assert (r[0][:55] == 0).all() and np.isclose(r[0][55, 0], 55 ** 2 - (np.arange(40) ** 2).mean()) and np.isclose(r[0][399, 0], 399 ** 2 - (np.arange(144, 384) ** 2).mean()) and np.isclose(r[1][0, 0], 400 ** 2 - (np.arange(160, 400) ** 2).mean())
def test_overall_loudness_of_a_person_does_not_matter(world):
    recs, *_ = world; W = rd.person_windows(A, recs["P01"]); V = rd.person_windows(A * 7, recs["P01"]); assert np.allclose(W["rel"], V["rel"], atol=1e-8)
def test_later_samples_change_no_earlier_strength(world):
    recs, *_ = world; x = recs["P00"][0]; y = (x[0].copy(), *x[1:]); y[0][:, 9000:] *= 5; a, b = (rd.person_windows(A, [q, q, q])["R"][0] for q in (x, y)); k = (9000 - 320) // 20 + 1; assert np.array_equal(a[:k], b[:k]) and not np.allclose(a[k:], b[k:])
def test_without_strength_the_lda_is_exactly_live_v1(world):
    _, W, ids, (old, new) = world; people = ids[3:]; X = np.concatenate([rl.rc.whiten(W[p]["X"], rl.ref(old["pop"], W[p]["S"], W[p]["n"])) for p in people]); y = (np.concatenate([W[p]["code"] for p in people]) > 0).astype(int); m = rd.lda(eb.features(X, old["move"]["F"]), y, eb.weights(y, np.repeat(people, [len(W[p]["n"]) for p in people])))
    assert all(np.allclose(m[k], old["move"][k], rtol=1e-9) for k in m); v = rl.fit(W, people, NAMES, A); assert all(np.array_equal(v[s][k], old[s][k]) for s in ("move", "hand") for k in v[s]) and new["hand"] is old["hand"] and len(new["move"]["mu"]) == 32
def test_new_detector_sees_a_shared_drop_the_old_one_misses(world):
    recs, W, ids, models = world; s = [[rd.person_scores(E, W[p], recs[p]) for E in rd.evidence(W[p], models)] for p in ids[:3]]; assert np.mean([q[0]["first"] for q in s]) < .65 and np.mean([q[1]["first"] for q in s]) > .95
def test_tested_people_never_influence_the_model(world):
    recs, W, ids, (_, new) = world; V = {**W, **{p: rd.person_windows(A, [(r[0][::-1] * 2, *r[1:]) for r in recs[p]]) for p in ids[:3]}}; m = rd.fit(V, ids[3:], NAMES, A)[1]; assert all(np.array_equal(m["move"][k], new["move"][k]) for k in m["move"])
def test_period_scores_use_only_windows_inside_the_period():
    e = np.arange(320, 2001, 20); v = np.zeros(len(e)); v[(e >= 400) & (e <= 700)] = 1; v[(e >= 1100) & (e <= 1400)] = 2; v[(e > 700) & (e < 1100)] = 99; assert rd.periods(e, v, [0, 700], [700, 1400]).tolist() == [1, 2]
def test_separation_by_hand(): assert rd.separation([0, 1], [1, 2, -1]) == pytest.approx((1.5 + 2 + 0) / 6)
def test_first_of_pair_scores_ignore_second_of_pair_trials(world):
    recs, W, _, _ = world; w = W["P00"]; r = recs["P00"]; j = [np.searchsorted(r[k][1], w["E"][k], "right") - 1 for k in range(3)]; E = [(np.where(q // 2 % 2 == 0, (q % 2) * 1., 5. * (q % 2 == 0)),) for q in j]; s = rd.person_scores(E, w, r); assert s["first"] == 1 and s["all"] < 1
def test_mixers_use_only_loaded_sensors_and_training_people():
    r = np.random.default_rng(0); B = np.stack([q @ q.T for q in r.normal(size=(6, 64, 80))]); D = dict(ids=list("abcdef"), broad=B); E = dict(ids=D["ids"], broad=B.copy()); E["broad"][0] = B[1] * 9
    for p in rd.PIPES: M = rd.mixer(D, p, ["a"]); assert M.shape == (8, len(NAMES)) and np.array_equal(M, rd.mixer(E, p, ["a"])) and np.allclose(M.sum(0)[[NAMES.index(c) for c in eb.LAYOUTS[rd.PIPES[p][0]]]].sum(), 0, atol=1e-9)
def test_holdout_people_are_refused():
    with pytest.raises(PermissionError): rd.load(eb.SPLIT["holdout"][0])
def test_careful_range_is_stricter():
    d = np.r_[np.full(50, .1), np.full(50, -.05)]; q = rd.careful(d, 0 * d); lo, hi = q["ci95"]; m = q["change"]; assert q["wide"] == pytest.approx([m + 1.5 * (lo - m), m + 1.5 * (hi - m)]) and q["clear"] == (q["wide"][0] > 0) and rd.careful(d * 0 + 1, 0)["clear"] and not rd.careful(-d, 0)["clear"]
