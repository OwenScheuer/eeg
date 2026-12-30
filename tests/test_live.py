"""Synthetic data only."""
import sys, pathlib, dataclasses; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pytest
import eeg_baseline as eb, personalize as pz, live, run_live as rl
from scipy.signal import resample_poly

NAMES = pz.SUB; N8 = eb.LAYOUTS["motor8"]; A = (np.eye(8) - 1 / 8) @ np.stack([[float(s == c) for s in NAMES] for c in N8]); SET = dict(half_life=.5, move=.2, hand=.2)
def recordings(seed, strength=6., trials=15):
    """Rest: strong 11 Hz rhythm over both hand areas. Imagining a hand quiets both, the opposite side more."""
    r = np.random.default_rng(seed); out = []
    for _ in range(3):
        a = np.arange(2 * trials) * 660; n = 2 * trials * 660; x = r.normal(size=(len(NAMES), n)) * 8; hands = []
        for k in range(trials): hands.append(int(r.integers(1, 3)) if k % 2 == 0 else 3 - hands[-1])
        code = np.zeros(2 * trials, int); code[1::2] = hands; t = np.arange(660) / 160
        for s, c in zip(a, code):
            for ch, own in (("C3", 2), ("C4", 1)): x[NAMES.index(ch), s:s + 660] += (8 - (strength * (1 if c == own else .35) if c else 0)) * np.sin(2 * np.pi * 11 * t + r.uniform(0, 6.3))
        out.append((x, a, a + 660, code))
    return out
@pytest.fixture(scope="module")
def world():
    recs = {f"P{i:02d}": recordings(i) for i in range(12)}; W = {p: rl.person_windows(A, r, True) for p, r in recs.items()}; ids = list(recs); m = {**rl.fit(W, ids[3:], NAMES, A), "settings": SET}; return recs, W, ids, m
def run(m, x, sizes=8, **k): P = live.Pipeline(m); return [u for b in live.ReplaySource(x, k.pop("names", NAMES), sizes=sizes, **k) for u in P.push(b)]
short = lambda recs: recs["P00"][0][0][:, :4000]

def test_the_decoder_is_only_given_samples_times_and_names():
    assert [f.name for f in dataclasses.fields(live.Block)] == ["data", "names", "fs", "start"]; b = next(iter(live.ReplaySource(np.zeros((3, 50)), "abc"))); assert set(vars(b)) == {"data", "names", "fs", "start"}
    src = (pathlib.Path(live.__file__)).read_text(); assert "load_person" not in src and "read_edf" not in src
def test_block_size_makes_no_difference(world):
    recs, _, _, m = world; x = short(recs); a = run(m, x, 4000); assert len(a) == (4000 - 320) // 20 + 1 
    for n in (1, [7, 33, 2, 150]): b = run(m, x, n); assert all(u[k] == v[k] for u, v in zip(a, b, strict=True) for k in ("end", "on", "shown")) and np.allclose([[u[k] for k in ("move", "hand", "m", "h")] for u in a], [[u[k] for k in ("move", "hand", "m", "h")] for u in b], rtol=0, atol=1e-9)
def test_later_samples_change_no_earlier_output(world):
    recs, _, _, m = world; x = short(recs); y = x.copy(); y[:, 2500:] = y[::-1, 2500:] * 3; a, b = run(m, x), run(m, y); k = sum(u["end"] <= 2500 for u in a); assert k == (2500 - 320) // 20 + 1 and a[:k] == b[:k] and a[k:] != b[k:]
def test_live_equals_the_offline_calculation_across_recordings(world):
    recs, W, _, m = world; s = rl.stream(m, recs["P00"]); e = rl.evidence(W["P00"], m)
    for g, (mv, hd), c in zip(s, e, W["P00"]["E"]): assert g["seen"].all() and np.array_equal(g["ends"], c) and np.allclose(g["move"], mv, atol=1e-7) and np.allclose(g["hand"], hd, atol=1e-7)
def test_alignment_leaves_out_windows_that_overlap_the_current_one(world):
    _, W, _, m = world; D = live.Decoder(m); C = W["P00"]["C"][0]
    for c in C[:40]: D(c)
    assert D.n == 24 and np.allclose(D.total, C[:24].sum(0)); D.new_stream(); assert D.n == 40; S, N = rl.earlier([C[:40], C[:30]]); assert N[0][39] == 24 and N[1][0] == 40 and np.allclose(S[1][16], C[:40].sum(0) + C[0])
def test_only_the_named_sensors_matter_and_order_does_not(world):
    recs, _, _, m = world; x = short(recs); i = [NAMES.index(c) for c in N8][::-1]; assert set(m["names"]) == set(N8); a = run(m, x); b = run(m, x[i], names=[c.upper() for c in N8[::-1]]); assert a == b
def test_lost_samples_switch_off_wait_two_seconds_and_keep_what_was_learned(world):
    recs, _, _, m = world; x = recs["P00"][0][0]; P = live.Pipeline(m); u = [v for b in live.ReplaySource(x[:, :6000], NAMES, lost=[(3000, 3040)]) for v in P.push(b)]; e = [v["end"] for v in u]; assert max(k for k in e if k < 3040) == 3000 and min(k for k in e if k > 3000) == 3360 and P.decoder.n > 100
    z = x[:, :6000].copy(); z[:, 3000:3040] = np.nan; assert run(m, z) == u and next(v for v in u if v["end"] == 3360)["on"] == 0
def test_resampler_is_causal_and_accurate():
    t = np.arange(5000) / 250; x = np.sin(2 * np.pi * 12 * t)[None]; R = lambda x, n: (lambda q: np.concatenate([q(x[:, i:i + n], i)[0] for i in range(0, x.shape[1], n)], 1))(live.Resampler(250)); y = R(x, 5000); assert abs(y.shape[1] - 3200) <= 1 and np.allclose(y, R(x, 7)) and np.allclose(y, R(x, 1))
    z = x.copy(); z[:, 3000:] = 9; k = int(2999 * .64); assert np.array_equal(R(z, 5000)[:, :k + 1], y[:, :k + 1]); assert .93 < np.abs(y[0, 500:]).max() < 1.02
def test_a_250_hz_headset_gives_nearly_the_same_answers(world):
    recs, _, _, m = world; x = recs["P01"][0][0]; a = run(m, x); b = run(m, resample_poly(x, 25, 16, axis=1), fs=250); n = min(len(a), len(b)) - 1; h = lambda u: np.array([v["hand"] for v in u[:n]]); assert np.corrcoef(h(a), h(b))[0, 1] > .97
def test_decision_rules():
    p = dict(half_life=.01, move=.5, hand=.5); s = live.fresh(); out = []
    for mv, hd in [(-1, 0), (.3, 2), (1, .1)] + [(1, 1)] * 5 + [(.4, .4)] * 2 + [(1, .1)] + [(1, 1)] * 2 + [(-1, -1)]: s, k = live.decide(s, mv, hd, p); out.append(live.NAMES[int(k)][0])
    assert "".join(out) == "ruu" + "uuurr" + "rr" + "u" + "uu" + "r" and live.DWELL == 4
def test_decision_is_the_same_one_by_one_and_together():
    r = np.random.default_rng(0); L = r.normal(size=(2, 300, 5)).cumsum(1) * .2; g = [dict(half_life=h, move=m, hand=.3) for h, m in ((.2, 0), (1, .5))]; G = {k: np.array([q[k] for q in g])[None] for k in g[0]}; s = live.fresh((5, 2)); a = []
    for t in range(300): s, k = live.decide(s, L[0, t][:, None], L[1, t][:, None], G); a.append(k)
    for i in range(5):
        for j in range(2):
            q = live.fresh()
            for t in range(300): q, k = live.decide(q, L[0, t, i], L[1, t, i], g[j]); assert k == a[t][i, j]
def test_scoring_by_hand():
    e = np.arange(320, 4000, 20); on = np.zeros(len(e), int); put = lambda a, b, v: on.__setitem__((e >= a) & (e < b), v); put(400, 500, 1); put(1000, 1100, -1); put(1200, 1300, 1); put(1900, 2700, 1)
    s = rl.score(e, on, [0, 700, 1400, 2100], [700, 1400, 2100, 2800], np.array([0, 1, 0, 2])); assert s["first"].tolist() == [-1, 0] and s["false"].tolist() == [1, 1] and s["after"].tolist() == [0, 0] and np.isclose(s["delay"][0], 300 / 160) and np.isnan(s["delay"][1])
    assert rl.lead(np.array([1, 0, -1, -1]), np.array([1, 1, -1, 1])) == pytest.approx((1 + (1 + 0 - 1) / 3) / 2)
def test_late_activations_are_counted_as_false_and_also_reported():
    e = np.arange(320, 4000, 20); on = np.where((e >= 1500) & (e < 1600) | (e >= 1800) & (e < 1900), 1, 0); s = rl.score(e, on, [0, 700, 1400], [700, 1400, 2100], np.array([0, 1, 0])); assert s["false"].tolist() == [0, 2] and s["after"].tolist() == [0, 1]
def test_training_windows_lie_inside_their_period(world):
    recs, W, _, _ = world; x, a, b, code = recs["P00"][0]; rows = rl.training_rows(W["P00"]["E"][0], a, code); assert len(rows) >= 116
    for w, c, t in rows: e = W["P00"]["E"][0][w]; j = np.searchsorted(a, e - 320, "right") - 1; assert a[j] + 80 <= e - 320 and e <= b[j] and code[j] == c and j // 2 == t
def test_models_and_settings_never_use_the_tested_people(world):
    recs, W, ids, m = world; V = {**W, **{p: rl.person_windows(A * 3, [(r[0][::-1], *r[1:]) for r in recs[p]], True) for p in ids[:3]}}; n = rl.fit(V, ids[3:], NAMES, A)
    for k in ("move", "hand"): assert all(np.array_equal(m[k][q], n[k][q]) for q in m[k])
    assert np.array_equal(m["pop"], n["pop"])
def test_hand_model_trains_on_first_of_pair_only(world):
    _, W, ids, m = world; V = {p: {**w, "code": np.where((w["trial"] % 2 == 1) & (w["code"] > 0), 3 - w["code"], w["code"])} for p, w in W.items()}; n = rl.fit(V, ids[3:], NAMES, A); assert np.array_equal(m["hand"]["coef"], n["hand"]["coef"])
def test_choosing_respects_the_false_activation_limit(world):
    recs, W, ids, m = world; E = {p: rl.evidence(W[p], m) for p in ids[:3]}; s, info = rl.choose(E, recs); assert info["allowed"] and info["false_per_minute"] <= rl.AIM_FA and s in rl.GRID
    q = rl.summarise({p: rl.stream({**m, "settings": s}, recs[p]) for p in ids[:3]}, recs, {p: np.zeros(45, int) for p in ids}); assert np.mean([v["lead"] for v in q.values()]) == pytest.approx(info["lead"]) and np.mean([v["false_per_minute"] for v in q.values()]) == pytest.approx(info["false_per_minute"])
def test_finds_a_made_up_signal_and_nothing_before_the_cue(world):
    recs, W, ids, m = world; E = {p: rl.evidence(W[p], m) for p in ids[3:]}; s, _ = rl.choose(E, recs); q = rl.summarise({p: rl.stream({**m, "settings": s}, recs[p]) for p in ids[:3]}, recs, {p: np.zeros(45, int) for p in ids}); assert np.mean([v["lead"] for v in q.values()]) > .5 and abs(np.mean([v["lead_precue"] for v in q.values()])) < .15
def test_verdict_needs_all_three():
    f = lambda lo, c, fa: rl.verdict(dict(lead=dict(ci95=[lo, .3]), false_per_minute=dict(mean=fa)), dict(lead=dict(mean=c)))["works"]; assert f(.01, .01, 2.) and not f(-.01, .1, 1) and not f(.1, 0, 1) and not f(.1, .1, 2.01)
def test_the_limit_wins_when_the_best_lead_would_break_it(monkeypatch):
    """Hand evidence is good but rest looks like movement, so the loosest settings lead most and also fire during rest."""
    r = np.random.default_rng(3); recs, E = {}, {}
    for p in "abcd":
        recs[p] = recordings(ord(p)); E[p] = []
        for x, a, b, code in recs[p]: e = np.arange(320, x.shape[1] + 1, 20); c = code[np.searchsorted(a, e - 160, "right") - 1]; w = lambda s: np.convolve(r.normal(size=len(e) + 7) * s, np.ones(8) / 8, "valid"); E[p].append((.4 + .3 * (c > 0) + w(1.5), np.select([c == 2, c == 1], [.8, -.8], 0.) + w(1.5)))
    s, info = rl.choose(E, recs); assert info["false_per_minute"] <= rl.AIM_FA and 0 < info["allowed"] < len(rl.GRID); monkeypatch.setattr(rl, "AIM_FA", 1e9); _, loose = rl.choose(E, recs); assert loose["false_per_minute"] > 1.5 and loose["lead"] > info["lead"]
