"""Synthetic data only."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts"), str(pathlib.Path(__file__).parent)]
import numpy as np, pytest
import eeg_baseline as eb, live, stages, run_live as rl, run_detector as rd, run_two_stage as ts

NAMES = rd.SUB; N8 = eb.LAYOUTS["motor8"]; A = (np.eye(8) - 1 / 8) @ np.stack([[float(s == c) for s in NAMES] for c in N8]); SET = dict(half_life=.25, move=.35, hand=.35)
def recordings(seed):
    """Imagining a hand quiets both hand areas, the opposite side more, and everything a little."""
    r = np.random.default_rng(seed); out = []
    for _ in range(3):
        a = np.arange(30) * 660; x = r.normal(size=(len(NAMES), 30 * 660)) * 8; hands = []; t = np.arange(660) / 160
        for k in range(15): hands.append(int(r.integers(1, 3)) if k % 2 == 0 else 3 - hands[-1])
        code = np.zeros(30, int); code[1::2] = hands
        for s, c in zip(a, code):
            for ch, own in (("C3", 2), ("C4", 1)): x[NAMES.index(ch), s:s + 660] += (8 - (6 * (1 if c == own else .35) if c else 0)) * np.sin(2 * np.pi * 11 * t + r.uniform(0, 6.3))
            if c: x[:, s:s + 660] *= .8
        out.append((x, a, a + 660, code))
    return out
@pytest.fixture(scope="module")
def world():
    recs = {f"P{i:02d}": recordings(i) for i in range(10)}; W = {p: rd.person_windows(A, r) for p, r in recs.items()}; ids = list(recs); old, new = rd.fit(W, ids[3:], NAMES, A); return recs, W, ids, dict(v1={**old, "settings": SET, "decision": "v1"}, two={**new, "settings": SET, "decision": "two_stage"})
def run(m, x, sizes=8, **k): P = stages.Pipeline(m); return [u for b in live.ReplaySource(x, NAMES, sizes=sizes, **k) for u in P.push(b)]
def steps(seq, p): 
    s = stages.fresh(); out = []
    for mv, h in seq: s, k = stages.decide(s, mv, h, p); out.append(stages.NAMES[int(k)][0])
    return "".join(out)

def test_decision_by_hand():
    p = dict(half_life=.001, move=.5, hand=.5)
    assert steps([(-1, 9), (.3, 9)] + [(1, 0)] * 5 + [(1, 9)] + [(.4, -9)] * 3 + [(.2, 9)] + [(1, -2)] * 4, p) == "ru" + "uuuss" + "r" + "rrr" + "u" + "uuul"
def test_hand_evidence_before_the_detector_fires_is_ignored():
    p = dict(half_life=.001, move=.5, hand=.5); assert steps([(.4, 50)] * 9 + [(1, -1)] * 4, p) == "u" * 12 + "l"
def test_evidence_starts_at_the_first_steady_update_and_is_an_average():
    p = dict(half_life=.001, move=.5, hand=1.); assert steps([(1, 5)] + [(1, 0)] * 3, p)[-1] == "r" and steps([(1, 3.9)] + [(1, 0)] * 3, p)[-1] == "s"
def test_no_hand_without_an_open_detector():
    r = np.random.default_rng(0); L = r.normal(size=(2, 4000)).cumsum(1) * .1; s = stages.fresh()
    for a, b in L.T: s, _ = stages.decide(s, a, b, SET); assert not (s["on"] and not s["open"])
def test_the_chosen_hand_stays_until_the_detector_closes():
    p = dict(half_life=.001, move=.5, hand=.5); assert steps([(1, 5)] * 4 + [(1, -99)] * 30 + [(0, 0)], p) == "uuu" + "r" * 31 + "u"
def test_pick_works_for_any_number_of_choices_such_as_five_fingers():
    s = stages.fresh_pick((), 5); yes = np.array(True); e = np.array([0, .1, 0, 2, .5])
    s = stages.pick(s, e, yes, ~yes, 1.); assert s["answer"] == 0; s = stages.pick(s, e, yes, yes, 1.6); assert s["answer"] == 0; s = stages.pick(s, e, yes, yes, 1.); assert s["answer"] == 4; s = stages.pick(s, e, ~yes, ~yes, 1.); assert s["answer"] == 0 and s["n"] == 0 and not s["total"].any()
def test_decision_is_the_same_one_by_one_and_together():
    r = np.random.default_rng(1); L = r.normal(size=(2, 300, 5)).cumsum(1) * .2; g = [dict(half_life=h, move=m, hand=.3) for h, m in ((.2, 0), (1, .5))]; G = {k: np.array([q[k] for q in g])[None] for k in g[0]}; s = stages.fresh((5, 2)); a = []
    for t in range(300): s, k = stages.decide(s, L[0, t][:, None], L[1, t][:, None], G); a.append(k)
    for i in range(5):
        for j in range(2):
            q = stages.fresh()
            for t in range(300): q, k = stages.decide(q, L[0, t, i], L[1, t, i], g[j]); assert k == a[t][i, j]
def test_block_size_makes_no_difference(world):
    recs, _, _, M = world; x = recs["P00"][0][0][:, :9000]; a = run(M["two"], x, 9000); b = run(M["two"], x, [7, 33, 2, 150]); assert len(a) == (9000 - 320) // 20 + 1 and all(u[k] == v[k] for u, v in zip(a, b, strict=True) for k in ("end", "on", "open", "shown")) and np.allclose([u["move"] for u in a], [u["move"] for u in b], rtol=0, atol=1e-9)
def test_later_samples_change_no_earlier_output(world):
    recs, _, _, M = world; x = recs["P00"][0][0][:, :12000]; y = x.copy(); y[:, 9000:] = y[::-1, 9000:] * 3; a, b = run(M["two"], x), run(M["two"], y); k = sum(u["end"] <= 9000 for u in a); assert k == (9000 - 320) // 20 + 1 and a[:k] == b[:k] and a[k:] != b[k:]
def test_v1_mode_equals_live_v1(world):
    recs, _, _, M = world; x = recs["P01"][0][0]; a = run(M["v1"], x); P = live.Pipeline(M["v1"]); b = [u for q in live.ReplaySource(x, NAMES) for u in P.push(q)]; assert all(u[k] == v[k] for u, v in zip(a, b, strict=True) for k in ("end", "move", "hand", "m", "h", "on", "shown"))
def test_stream_equals_offline_and_continues_across_recordings(world):
    recs, W, _, M = world; s = ts.run_person(M["two"], recs["P00"], recs["P01"][0][0][:, :9600]); e = rd.evidence(W["P00"], [M["two"]])[0]
    for g, (mv, hd), c in zip(s["tasks"], e, W["P00"]["E"]): assert np.array_equal(g["ends"], c) and np.allclose(g["move"], mv, atol=1e-7) and np.allclose(g["hand"], hd, atol=1e-7)
    y = recs["P01"][0][0][:, :9600]; assert np.allclose(s["rest_fresh"]["move"], [u["move"] for u in run(M["two"], y)], atol=1e-9) and not np.allclose(s["rest_fresh"]["move"], s["rest_warm"]["move"])
def test_lost_samples_close_everything(world):
    recs, _, _, M = world; u = run(M["two"], recs["P00"][0][0][:, :9000], lost=[(6000, 6040)]); e = [v["end"] for v in u]; assert max(k for k in e if k < 6040) == 6000 and min(k for k in e if k > 6000) == 6360; v = next(v for v in u if v["end"] == 6360); assert v["on"] == 0 and v["open"] == 0
def test_outcomes_by_hand_and_sum_to_one():
    e = np.arange(320, 20001, 20); a = np.arange(30) * 660; code = np.zeros(30, int); code[1::2] = [1, 2] * 7 + [1]; on = np.zeros(len(e), int); op = np.zeros(len(e), int); t = lambda k: a[4 * k + 1]
    def put(v, lo, hi, z): v[(e >= lo) & (e < hi)] = z
    put(on, t(0) + 100, t(0) + 200, -1); put(on, t(1) + 100, t(1) + 200, 1); put(on, t(2) - 100, t(2) + 50, -1); put(op, t(3) + 100, t(3) + 300, 1); op[on != 0] = 1
    o = ts.outcomes([dict(ends=e, on=on, open=op)], [(None, a, a + 660, code)]); assert all(np.isnan(v) for v in o.values())   # one recording with only left first-of-pair trials
    c2 = code.copy(); c2[17::4] = 2; o = ts.outcomes([dict(ends=e, on=on, open=op)], [(None, a, a + 660, c2)]); assert o == pytest.approx(dict(correct=.125, wrong=.125, already_on=.125, side_unclear=.125, not_detected=.5)) and sum(o.values()) == pytest.approx(1)
def test_timing_by_hand():
    e = np.arange(320, 4000, 20); v = np.zeros(len(e)); v[(e >= 700) & (e < 900)] = 1; v[(e >= 1500) & (e < 1520)] = 1; c = ts.timing([dict(ends=e, on=v)], [(None, np.array([0, 660, 1320]), np.array([660, 1320, 1980]), np.array([0, 1, 0]))], "on"); assert c[0, 0].tolist() == [1] + [0] * 7 and c[1, 0].tolist() == [0, 0, 1] + [0] * 5 and np.allclose(c[0, 1], [.5] * 8) 
def test_choosing_respects_the_limit_and_matches_the_stream(world):
    recs, W, ids, M = world; E = {p: rd.evidence(W[p], [M["two"]])[0] for p in ids[:3]}; s, info = ts.choose(E, recs); assert info["allowed"] and info["false_per_minute"] <= rl.AIM_FA and s in rl.GRID
    S = {p: ts.run_person({**M["two"], "settings": s}, recs[p], recs[p][0][0][:, :9600]) for p in ids[:3]}; P = ts.summarise(S, {p: recs[p] for p in S}, {p: np.zeros(45, int) for p in S}); assert np.mean([q["lead"] for q in P.values()]) == pytest.approx(info["lead"]) and np.mean([q["false_per_minute"] for q in P.values()]) == pytest.approx(info["false_per_minute"]); T = ts.table(P)
    assert T["correct"]["mean"] > .6 and abs(T["lead_precue"]["mean"]) < .2 and T["missed"]["mean"] == pytest.approx(1 - T["correct"]["mean"] - T["wrong"]["mean"]) and sum(v["mean"] for v in T["outcomes"].values()) == pytest.approx(1)
def test_the_limit_wins_when_the_best_lead_would_break_it(monkeypatch):
    r = np.random.default_rng(3); recs, E = {}, {}
    for p in "abcd":
        recs[p] = recordings(ord(p)); E[p] = []
        for x, a, b, code in recs[p]: e = np.arange(320, x.shape[1] + 1, 20); c = code[np.searchsorted(a, e - 160, "right") - 1]; w = lambda s: np.convolve(r.normal(size=len(e) + 7) * s, np.ones(8) / 8, "valid"); E[p].append((.4 + .3 * (c > 0) + w(1.5), np.select([c == 2, c == 1], [.8, -.8], 0.) + w(1.5)))
    _, info = ts.choose(E, recs); assert info["false_per_minute"] <= rl.AIM_FA and 0 < info["allowed"] < len(rl.GRID); monkeypatch.setattr(rl, "AIM_FA", 1e9); _, loose = ts.choose(E, recs); assert loose["false_per_minute"] > 1.5 and loose["lead"] > info["lead"]
def test_verdict_needs_every_line():
    def v(c=.25, w=.08, m=.7, f=2., d=2.5, g=True, cc=.2, cg=True, k=True): return ts.verdict(dict(correct=dict(mean=c), wrong=dict(mean=w), missed=dict(mean=m), false_per_minute=dict(mean=f), delay_seconds=dict(median=d)), dict(clear=g), [dict(correct=dict(mean=.3)), dict(correct=dict(mean=cc))], [dict(clear=True), dict(clear=cg)], k)["passed"]
    assert v() and not any((v(c=.249), v(w=.081), v(m=.701), v(f=2.01), v(d=2.51), v(d=None), v(g=False), v(cc=.199), v(cg=False), v(k=False)))
def test_holdout_people_are_refused():
    with pytest.raises(PermissionError): ts.load_rest(eb.SPLIT["holdout"][0])
def test_a_hand_left_closed_into_rest_counts_once():
    e = np.arange(320, 8000, 20); a = np.arange(6) * 1000; code = np.array([0, 1, 0, 2, 0, 1]); on = np.zeros((len(e), 3), int); put = lambda k, lo, hi: on.__setitem__(((e >= lo) & (e < hi), k), 1)
    put(0, 1500, 2400); put(1, 1500, 2200); put(1, 3500, 4310); put(2, 2100, 2600); assert ts.carried(e, on, a, a + 1000, code).tolist() == [1, 0, 0]
def test_without_the_carry_rule_choosing_equals_live_v1(world):
    recs, W, ids, M = world; E = {p: rd.evidence(W[p], [M["two"]])[0] for p in ids[:3]}; assert ts.choose(E, recs, live, 0) == rl.choose(E, recs)
def test_a_latched_hand_cannot_hide_from_the_limit():
    """Movement evidence stays high through rest: without the carry rule this looks almost free of false activations."""
    recs = {"a": recordings(1), "b": recordings(2)}; E = {}
    for p in recs:
        E[p] = []
        for x, a, b, code in recs[p]: e = np.arange(320, x.shape[1] + 1, 20); c = code[np.searchsorted(a, e - 100, "right") - 1]; since = e - a[np.searchsorted(a, e - 100, "right") - 1]; E[p].append((np.where((c == 0) & (since > 560), -1., 1.), np.select([c == 2, c == 1], [9., -9.], 0.)))
    assert ts.choose(E, recs, stages, 0)[1]["false_per_minute"] < 1 and ts.choose(E, recs)[1]["false_per_minute"] <= rl.AIM_FA and ts.choose(E, recs)[1]["lead"] < ts.choose(E, recs, stages, 0)[1]["lead"]
