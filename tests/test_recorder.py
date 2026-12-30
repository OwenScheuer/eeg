"""The recorder, tested with a made-up headset on a made-up clock, so 20 minutes take a second."""
import json, pathlib, sys; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import numpy as np, pytest
import recorder as rc

class Clock:
    def __init__(self): self.t = 1000.
    def __call__(self): return self.t
    def sleep(self, s): self.t += s
def record(tmp, which="short", minutes=None, pulses=(), before=None, complete=True, **kw):
    """Plays a whole session: the page's part is done here, one event at a time, 0.3 s ahead as the real page does."""
    c = Clock(); h = rc.SimulatedHeadset(clock=c, sleep=c.sleep, **{"seed": 3, **kw}); h.pulses = [c.t + p for p in pulses]; r = rc.Recorder(h, "P01", which, seed=5, home=tmp, clock=c); at = c.t + 2; todo = []; truth = {}
    for b in r.plan:
        for t in b["trials"]: at += t["gap"]; todo += [("cue", at, t["id"]), ("end", at + t["seconds"], t["id"])]; truth[t["id"]] = at; at += t["seconds"]
    stop = at + 1 if minutes is None else c.t + 60 * minutes
    for b in h.blocks():
        r.add(b)
        while todo and todo[0][1] - .3 <= c.t: p, a, k = todo.pop(0); r.event(p, a, k)
        if before: before(r, c)
        if c.t > stop: break
    r.finish(complete); return r.dir, truth, h

def test_sides_are_balanced_and_not_in_pairs():
    same = []
    for seed in range(60):
        P = rc.schedule("full", seed); T = [t for b in P for t in b["trials"]]; n = lambda k, s: sum(t["kind"] == k and t["side"] == s for t in T); assert (n("imagine", "left"), n("imagine", "right"), n("listen", "left"), n("listen", "right"), n("rest", None)) == (40, 40, 20, 20, 40) and [t["id"] for t in T] == list(range(len(T))) and all(2.5 <= t["gap"] <= 4.5 for t in T if t["kind"] != "quiet")
        s = [t["side"] for t in T if t["kind"] == "imagine"]; same += [a == b for a, b in zip(s[::2], s[1::2])]
    assert .45 < np.mean(same) < .55 and rc.schedule("full", 1) == rc.schedule("full", 1) != rc.schedule("full", 2); assert 18 < sum(t["gap"] + t["seconds"] for t in T) / 60 < 26
def test_every_sample_and_time_comes_back(tmp_path):
    kept = []; c = Clock(); h = rc.SimulatedHeadset(clock=c, sleep=c.sleep, loss=.01, seed=1); r = rc.Recorder(h, "P01", "short", home=tmp_path, clock=c)
    for b in h.blocks():
        r.add(b); kept.append(b)
        if c.t > 1030: break
    s = rc.load_session(r.finish(False)); first = kept[0].start
    for b in kept: assert np.array_equal(s["x"][:, b.start - first:b.start - first + b.data.shape[1]], b.data)
    got = sum(b.data.shape[1] for b in kept); assert np.isnan(s["x"][0]).sum() == s["x"].shape[1] - got > 0 and not s["info"]["complete"] and r.lost == s["x"].shape[1] - got
def test_trial_times_are_right_despite_delays_a_wrong_clock_and_losses(tmp_path):
    d, truth, h = record(tmp_path, "full", drift=100e-6, latency=.06, jitter=.01); t0 = 1000.; s = rc.load_session(d, delay=.06); true = lambda t: (t - t0) * h.rate; e = [(t["start"] - true(truth[t["id"]])) / 250 * 1000 for t in s["trials"]]; assert len(e) == 162 and np.abs(e).max() < 8 and abs(s["true_rate"] / h.rate - 1) < 5e-6
    raw = [(t["start"] - true(truth[t["id"]])) / 250 * 1000 for t in rc.load_session(d)["trials"]]; assert -70 < np.mean(raw) < -50 and not rc.load_session(d)["delay_known"]
def test_fixed_delay_can_be_measured_from_pulses(tmp_path):
    p = list(np.arange(5, 40, 3.)); d, _, h = record(tmp_path, minutes=.75, pulses=p, latency=.05); got, spread = rc.delay_from_pulses(d, "C3", [1000 + q for q in p]); assert abs(got - .05) < .006 and spread < .012
def test_the_right_side_ends_up_on_the_right_trial(tmp_path):
    d, _, _ = record(tmp_path, "full"); s = rc.load_session(d, delay=.03); x = np.nan_to_num(s["x"]); f = np.arange(500) / 2; ok = {"imagine": [], "listen": []}
    for t in s["trials"]:
        if t["kind"] not in ok: continue
        w = x[:, t["start"] + 125:t["start"] + 625]; p = (np.abs(np.fft.rfft(w - w.mean(1, keepdims=True), axis=1)) ** 2)[:, 17:24].sum(1); ok[t["kind"]].append(("left" if p[2] < p[0] else "right") == t["side"])
    assert np.mean(ok["imagine"]) > .95 and .2 < np.mean(ok["listen"]) < .8
def test_the_live_decoder_accepts_the_blocks():
    import live; c = Clock(); h = rc.SimulatedHeadset(clock=c, sleep=c.sleep, loss=0); n = 4; model = dict(names=h.names, A=np.eye(n) - 1 / n, pop=np.stack([np.eye(n) / n] * 6), settings=dict(half_life=.5, move=0, hand=0)); one = dict(F=np.ones((1, 6, 1, n)) * np.array([1, 0, -1, 0]), mu=np.zeros(6), sd=np.ones(6), coef=np.zeros((2, 6)), bias=np.zeros(2)); P = live.Pipeline(model | dict(move=one, hand=one)); out = []
    for b in h.blocks():
        out += P.push(b)
        if c.t > 1010: break
    assert 60 <= len(out) <= 66
def test_a_crash_leaves_a_readable_session(tmp_path):
    c = Clock(); h = rc.SimulatedHeadset(clock=c, sleep=c.sleep); r = rc.Recorder(h, "P01", "short", home=tmp_path, clock=c)
    for b in h.blocks():
        r.add(b)
        if c.t > 1010 and r.log.tell() == 0: r.event("cue", c.t + .3, 1)
        if c.t > 1020: break
    r.raw.flush(); r.table.flush(); (r.dir / "samples.f32").write_bytes((r.dir / "samples.f32").read_bytes()[:-37]); (r.dir / "blocks.csv").write_text((r.dir / "blocks.csv").read_text() + "123,1"); s = rc.load_session(r.dir); assert s["x"].shape[1] > 4500 and s["trials"][0]["status"] == "unfinished" and rc.report(r.dir)["complete"] is False
def test_changed_files_are_noticed(tmp_path):
    d, _, _ = record(tmp_path, minutes=.2); f = d / "samples.f32"; f.chmod(0o644); b = bytearray(f.read_bytes()); b[100] ^= 1; f.write_bytes(b)
    with pytest.raises(RuntimeError, match="changed"): rc.load_session(d)
def test_wrong_input_is_refused(tmp_path):
    c = Clock(); h = rc.SimulatedHeadset(clock=c, sleep=c.sleep)
    for bad in ("Owen", "P1", "../P01", "P01x", ""):
        with pytest.raises(ValueError): rc.Recorder(h, bad, "short", home=tmp_path)
    r = rc.Recorder(h, "P01", "short", home=tmp_path, clock=c); assert r.dir.parent.name == "simulated"
    for a in (("cue", c.t + 60, 1), ("cue", c.t, 999), ("cue", float("nan"), 1), ("hack", c.t, 1), ("rating", c.t, None, 9)):
        with pytest.raises(ValueError): r.event(*a)
    x = np.zeros((4, 5), np.float32); r.add(rc.Block(x, h.names, 250, 100))
    for b in (rc.Block(x, h.names, 250, 0), rc.Block(x, ["A", "B", "C", "D"], 250, 105), rc.Block(x, h.names, 125, 105)):
        with pytest.raises(RuntimeError): r.add(b)
    r.finish(False)
    with pytest.raises(ValueError): r.event("cue", c.t, 1)
def test_quality_words():
    r = np.random.default_rng(0); t = np.arange(1000) / 250; x = r.normal(size=(4, 1000)) * 5; x[1] = 7; x[2] += 200 * np.sin(2 * np.pi * 60 * t); x[3] *= 60; assert [q["state"] for q in rc.quality(x, 250, list("ABCD"))] == ["Good", "Flat", "Mains hum", "Noisy"] and rc.quality(x[:, :50], 250, list("ABCD"))[0]["state"] == "Waiting"
def test_stopped_trials_are_marked(tmp_path):
    def before(r, c):
        if c.t > 1016 and not getattr(r, "did", 0): r.did = 1; r.event("stopped", c.t, 1)
    d, _, _ = record(tmp_path, minutes=.32, before=before); s = {t["id"]: t["status"] for t in rc.load_session(d)["trials"]}; assert s[1] == "stopped" or 1 not in s
def test_very_short_and_badly_delayed_recordings_still_line_up():
    r = np.random.default_rng(0); n = np.full(4000, 12); start = np.cumsum(n) - n; true = lambda i: 500 + .03 + i / 250.02; late = r.exponential(.004, 4000); late[2000:] += r.uniform(0, .3, 2000) * (r.random(2000) < .5); arrived = true(start + 11) + late
    a, b = rc.arrival_line(start, n, arrived, 250); assert max(abs(a + b * i - true(i)) for i in (0, 24000, 47999)) < .003
    a, b = rc.arrival_line(start[:150], n[:150], arrived[:150], 250); assert abs(a + b * 900 - true(900)) < .003
