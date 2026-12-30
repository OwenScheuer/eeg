"""Dry-electrode tests (docs/SHIN_PLAN.md). Every signal here is made up; only file times and the exclusion list are real."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import datetime as dt, json
import numpy as np, pytest
import run_shin as rs, shin as sh, personalize as pz

def labels(r, n): y = r.integers(0, 2, n); y[1::2] = 1 - y[:n - 1:2][:len(y[1::2])]; return y
def covs(r, y, signal, shift):
    """Random trials: right makes C3 weaker, left makes C4 weaker, at 8-12 Hz. shift: a fixed mixing for the whole dataset or person."""
    out = np.empty((len(y), 6, 14, 14))
    for i, c in enumerate(y):
        g = np.ones((6, 14)); g[0, 3 if c else 5] -= signal
        for b in range(6): x = shift @ (g[b][:, None] * r.normal(size=(14, 120))); out[i, b] = x @ x.T / 120
    return out
def make(signal=.35, seed=0, runs=8, ids=("D01", "D02", "D04", "D05", "D06", "D08", "D09", "D10"), steer=None):
    r = np.random.default_rng(seed); mix = lambda s: np.eye(14) + s * r.normal(size=(14, 14)); P = [f"S{i:03d}" for i in range(16)]; D = dict(ids=np.array(P), who=np.repeat(P, 45), run=np.tile(np.repeat([0, 1, 2], 15), 16), trial=np.tile(np.arange(15), 48))
    D["y"] = np.concatenate([labels(r, 15) for _ in range(48)]); D["post"] = np.concatenate([covs(r, D["y"][D["who"] == p], signal, mix(.05)) for p in P]); D["broad"] = np.stack([np.eye(14) / 14] * 16)
    n = len(ids) * runs * 24; S = dict(ids=np.array(ids), who=np.repeat(ids, runs * 24), run=np.tile(np.repeat(np.arange(runs), 24), len(ids)), trial=np.tile(np.arange(24), len(ids) * runs), y=np.concatenate([labels(r, 24) for _ in range(len(ids) * runs)]), broad=np.stack([np.eye(14) / 14] * len(ids)), use=r.random(n) > .1, eye=r.normal(size=(n, 13)), cursor=r.normal(size=n), lost=np.zeros(n))
    S["steer"] = np.concatenate([covs(r, S["y"][S["who"] == p], signal if steer is None else steer, mix(.15)) for p in ids])
    for w in ("target", "pre"): S[w] = covs(r, S["y"], 0, np.eye(14))
    return D, S
@pytest.fixture(scope="module")
def data(): D, S = make(); X = rs.shin_inputs(S, "nine", "steer"); return D, S, X, rs.train(D, "nine")

def test_nine_runs_left_out_and_the_rest_in_order_of_time():
    e = json.loads((rs.ROOT / "configs/shin_exclusions.json").read_text())["excluded"]; assert len(e) == 9 and sum(x["reason"] == "copy" for x in e) == 7; total = 0
    for p in sh.SPLIT["development"]:
        r = rs.runs_in_order(p); t = [dt.datetime.fromisoformat(sh.header(sh.path(p, k).read_bytes())[3]["StorageTime"]) for k in r]; total += len(r); assert t == sorted(t) and len({x.date() for x in t}) == 1 and not {(p, k) for k in r} & rs.EXCLUDED
    assert total == 79
def test_windows_use_nothing_from_after_steering():
    r = np.random.default_rng(1); x = r.normal(size=(14, 6000)) * 10; T = [dict(shown=1500, start=1980, stop=2400, end=2600), dict(shown=3300, start=3780, stop=3900, end=4100)]; c = np.full(6000, 3000); a = rs.run_features(x, T, c); y = x.copy(); y[:, 2400:] += 500; b = rs.run_features(y, T, c)
    assert list(a["use"]) == [True, False] and np.allclose(a["steer"][0], b["steer"][0]) and np.allclose(a["target"][0], b["target"][0]); y = x.copy(); y[:, 1500:] += 500; b = rs.run_features(y, T, c); assert np.allclose(a["pre"][0], b["pre"][0]) and not np.allclose(a["target"][0], b["target"][0])
    y = x.copy(); y[:, 1980:] += 500; assert np.allclose(a["target"][0], rs.run_features(y, T, c)["target"][0])
def test_transfer_never_looks_ahead_or_at_the_pair_partner(data):
    D, S, X, M = data; a = rs.transfer(S, X, M, S["use"]); t = 24 * 3 + 10; Y = X.copy(); Y[t + 1:192] = np.roll(X[t + 1:192], 7, 0); assert np.array_equal(a[:t + 1], rs.transfer(S, Y, M, S["use"])[:t + 1]); Y = X.copy(); i = np.flatnonzero(S["use"][:t - 2:2])[-1] * 2; Y[i] = X[300]; b = rs.transfer(S, Y, M, S["use"]); assert np.array_equal(a[i + 1], b[i + 1]) and a[t] != b[t]
    u = np.flatnonzero(~S["use"][:t - 2])[-1]; Y = X.copy(); Y[u] = X[300]; b = rs.transfer(S, Y, M, S["use"]); assert np.array_equal(np.delete(a, u), np.delete(b, u))
def test_practice_comes_only_from_earlier_runs(data):
    D, S, X, M = data; a, _ = rs.practice(S, X, M, S["use"]); assert np.isnan(a[4, "label", 4][S["run"] < 4]).all() and np.isnan(a[6, "label", 6][S["run"] < 6]).all() and not np.isnan(a[6, "label", 6][S["run"] >= 6]).any()
    late = (S["run"] >= 4) & (S["who"] == "D01"); one = np.flatnonzero(late)[5]; Y = X.copy(); Y[late & (np.arange(len(X)) != one)] = X[400]; R = dict(S, y=np.where(S["run"] >= 4, 1 - S["y"], S["y"])); b, _ = rs.practice(R, Y, M, S["use"])
    for k in ((4, "free", 4), (4, "label", 4), (4, "label", 2)): assert np.isclose(a[k][one], b[k][one], atol=1e-5)
    gap = np.isin(S["run"], (2, 3)); Y = X.copy(); Y[gap] = X[400]; b, _ = rs.practice(S, Y, M, S["use"])
    for k in ((4, "label", 2), (4, "free_live", 2), (4, "free_live", 0)): assert np.allclose(a[k], b[k], equal_nan=True, atol=1e-5)
    assert not np.allclose(a[4, "label", 4], b[4, "label", 4], equal_nan=True); b, _ = rs.practice(dict(S, y=1 - S["y"]), X, M, S["use"]); assert np.array_equal(a[4, "free", 4], b[4, "free", 4], equal_nan=True) and not np.allclose(a[4, "label", 4], b[4, "label", 4], equal_nan=True)
    j = late & (S["run"] > 4); Y = X.copy(); Y[j] = X[400]; b, _ = rs.practice(S, Y, M, S["use"]); assert np.array_equal(a[4, "label_live", 4][late & ~j], b[4, "label_live", 4][late & ~j])
def test_cleaning_uses_other_people_and_removes_what_the_forehead_predicts():
    r = np.random.default_rng(2); s = r.normal(size=(14, 4000)); e = r.normal(size=(2, 4000)) * 5; W = np.zeros((14, 2)); W[:12] = r.normal(size=(12, 2)) * .3; W[12:] = np.eye(2); x = s + W @ e; T = rs.cleaner([x @ x.T / 4000]); A = rs.mixer("nine", T); before = np.abs(np.corrcoef(rs.mixer("nine") @ x, e)[:9, 9:]).max(); assert np.abs(np.corrcoef(A @ x, e)[:9, 9:]).max() < .1 < .5 < before and np.allclose(A @ np.ones(14), 0)
    D, S = make(runs=6); R = np.random.default_rng(3); S["broad"] = np.stack([(lambda q: q @ q.T)(R.normal(size=(14, 30))) for _ in range(8)]); a = rs.shin_inputs(S, "nine_eyeclean", "steer"); B = S["broad"].copy(); B[5] *= R.random((14, 14)); assert S["ids"][5] == "D08" and np.array_equal(a, rs.shin_inputs(dict(S, broad=B), "nine_eyeclean", "steer")); B = S["broad"].copy(); B[0] = np.eye(14); b = rs.shin_inputs(dict(S, broad=B), "nine_eyeclean", "steer"); own = S["who"] == "D01"; assert np.array_equal(a[own], b[own]) and not np.allclose(a[~own], b[~own])
def test_exact_test_and_holm():
    assert rs.exact(np.ones(8)) == 1 / 256 and rs.exact(-np.ones(8)) == 1 and rs.exact([1, -1]) == .75; assert np.allclose(rs.holm([.01, .04, .03, .5]), [.04, .09, .09, .5])
def test_pretend_cursor():
    assert rs.drive(np.ones(20), .25) == (1, 4) and rs.drive(-np.ones(20), .25) == (-1, 4) and rs.drive(np.tile([1, -1], 10), .25) == (0, 20) and rs.hits(np.ones(20), .25) == 5 and rs.hits(np.empty(0), .25) == 0
def test_steering_counts_sides_rests_and_cut_trials():
    T = np.array([[1000 + 3000 * i, 1500 + 3000 * i, 3000 + 3000 * i, 3200 + 3000 * i] for i in range(24)]); T[2, 2:] = [5000 + 2750, 5000 + 2950]; y = np.tile([0, 1, 1, 0], 6); S = dict(ids=["D01"], who=np.repeat("D01", 24), run=np.zeros(24, int), trial=np.arange(24), y=y, times=T, result=np.zeros(24, int), code=2 - y); e = np.arange(500, 75000, 31.25); h = np.zeros(len(e))
    for i in range(24): h[(e > T[i, 1]) & (e <= T[i, 2])] = (2 * y[i] - 1) * (0 if i in (2, 4) else -1 if i == 6 else 1)
    a = rs.steering(S, {"D01": [(e, h)]}, 1.)[0]["1.0"]; left, right = a["by_side"]["0"], a["by_side"]["1"]; assert right["cut short"] == pytest.approx(1 / 6) and right["wrong"] == pytest.approx(1 / 6) and right["correct"] == pytest.approx(4 / 6) and left["timeout"] == pytest.approx(1 / 6) and left["correct"] == pytest.approx(5 / 6) and a["rest_per_minute"]["mean"] == 0 and a["seconds_when_correct"] == 2 and a["original timeout"]["mean"] == 1
def test_whole_analysis_finds_a_planted_signal_and_nothing_in_noise():
    a, _, _ = rs.analyse(*make(.35), shuffles=20); assert a["test1"]["passed"] and a["tables"]["nine|transfer"]["balanced"] > .65 and a["tables"]["nine|pre"]["balanced"] < .58 and a["scrambled"]["p"] < .06
    s = [rs.analyse(*make(.35, seed=k, steer=0), shuffles=0)[0] for k in (1, 2)]; assert all(abs(q["tables"]["nine|transfer"]["balanced"] - .5) < .06 and not q["test1"]["passed"] and not q["test3"]["passed"] for q in s)
