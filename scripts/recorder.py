"""Records a session from any headset, with exact trial times. Works today with a made-up headset; a real one needs only a new source.

A source is an object with `names`, `fs`, `simulated` and `blocks()`, which yields Block. Everything else stays the same.
Files of one session: samples.f32 (samples x sensors, microvolts), blocks.csv (first sample, count, arrival time), events.jsonl, session.json.
All times are seconds on this computer's steady clock, so changing the wall clock can't move a trial."""
import csv, hashlib, json, pathlib, random, re, threading, time
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, lfilter, sosfiltfilt

ROOT = pathlib.Path(__file__).resolve().parents[1]; HOME = ROOT / "recordings"

@dataclass
class Block:                                  # same fields as live.Block, so the live decoder accepts it unchanged
    data: np.ndarray                          # sensors x samples, in microvolts
    names: list
    fs: float
    start: int                                # number of the first sample since the headset started; a jump means lost samples

# ---------- the session: what is asked, and when ----------
TEXT = dict(imagine=("Imagine squeezing", "When you hear left or right, imagine squeezing that fist until the soft tone. Keep your hands open and still."),
            listen=("Just listen", "You will hear the same words. Do nothing with them. Don't imagine squeezing."),
            squeeze=("Really squeeze", "When you hear left or right, squeeze that fist until the soft tone."),
            blink=("Blink", "Blink once each time you hear the soft tone."),
            closed=("Eyes closed", "Close your eyes now and relax. Open them at the soft tone."),
            quiet=("Quiet rest", "Look at the dot and relax. Nothing will happen for a while."))
def block(kind, trials, rate=False): return dict(kind=kind, title=TEXT[kind][0], text=TEXT[kind][1], rate=rate, trials=trials)
def schedule(which, seed, fast=1.):
    """Blocks of trials. Sides are shuffled over the whole session, so neither a pair nor a block gives the next side away. fast > 1 shortens every time, for testing."""
    r = random.Random(seed); gap = lambda: round(r.uniform(2.5, 4.5) / fast, 3); trial = lambda kind, side=None, seconds=4., wait=None: dict(kind=kind, side=side, sound=side or ("tone" if kind == "blink" else None), gap=gap() if wait is None else wait / fast, seconds=seconds / fast, tone=kind != "blink")
    def sides(n): s = ["left", "right"] * (n // 2); r.shuffle(s); return iter(s)
    def mixed(kind, side, cued, rests): t = [trial(kind, next(side)) for _ in range(cued)] + [trial("rest") for _ in range(rests)]; r.shuffle(t); return block(kind, t, kind == "imagine")
    if which == "check": side = sides(20); out = [block("closed", [trial("closed", seconds=30, wait=1)]), block("blink", [trial("blink", seconds=1) for _ in range(10)])] + [mixed("squeeze", side, 10, 5) for _ in range(2)]
    else:
        n = dict(full=(10, 5), short=(1, 1))[which]; quiet = 60 if which == "full" else 5; a, b = sides(8 * n[0]), sides(8 * n[1]); mid = [mixed("imagine", a, 8, 3) for _ in range(n[0])] + [mixed("listen", b, 8, 2) for _ in range(n[1])]; r.shuffle(mid)
        out = [block("quiet", [trial("quiet", seconds=quiet, wait=1)]), *mid, block("quiet", [trial("quiet", seconds=quiet, wait=1)])]
    k = 0
    for b in out:
        for t in b["trials"]: t["id"] = k; k += 1
    return out

# ---------- made-up headset ----------
class SimulatedHeadset:
    """Noise with a 10 Hz rhythm, blinks and mains hum, sent the way wireless headsets do: uneven blocks, delays, a slightly wrong clock, lost samples.
    `tell` lets a made-up person follow the instructions, so a session can be checked from start to finish. It is not real brain activity."""
    simulated = True
    def __init__(self, names=("C3", "Cz", "C4", "Pz"), fs=250, seed=0, drift=40e-6, latency=.03, jitter=.004, loss=.0005, sizes=(10, 14, 7, 21), clock=time.monotonic, sleep=time.sleep):
        self.names, self.fs, self.latency, self.jitter, self.loss, self.sizes, self.clock, self.sleep = list(names), fs, latency, jitter, loss, sizes, clock, sleep; self.rate = fs * (1 + drift); self.r = np.random.default_rng(seed); self.told = []; self.pulses = []; self.stop = threading.Event()
    def tell(self, kind, side, a, b): self.told.append((kind, side, a, b))
    def make(self, t):
        n, k = len(t), len(self.names); z = getattr(self, "z", None) or [np.zeros((k, 1)), 1.]; slow, z[0] = lfilter([1], [1, -.97], self.r.normal(size=(k, n)) * 2.2, axis=1, zi=z[0]); z[1] += .02 * (1 - z[1]) + .03 * self.r.normal(); self.z = z; amp = np.full((k, n), 7. * max(.4, z[1]))
        for kind, side, a, b in self.told[-4:]:
            if kind in ("imagine", "squeeze"): i = (t > a + .4) & (t < b); amp[[j for j, c in enumerate(self.names) if c[-1] in ("4" if side == "left" else "3")]] *= np.where(i, .35, 1)
            if kind == "closed": amp *= np.where((t > a) & (t < b), 3, 1)
        x = slow + amp * np.sin(2 * np.pi * 10 * t + np.arange(k)[:, None] * .3) + 2 * np.sin(2 * np.pi * 60 * t)
        for p in self.pulses: x += 400 * ((t >= p) & (t < p + .02))
        return x
    def blocks(self):
        t0 = self.clock(); i = 0; arrive = t0
        for j in range(10 ** 9):
            n = self.sizes[j % len(self.sizes)]; t = t0 + np.arange(i, i + n) / self.rate; arrive = max(arrive, t[-1] + self.latency + self.r.exponential(self.jitter)); wait = arrive - self.clock()
            if wait > 0: self.sleep(wait)
            if self.stop.is_set(): return
            if self.r.random() >= self.loss * n: yield Block(self.make(t).astype(np.float32), self.names, self.fs, i)
            i += n

# ---------- writing ----------
PHASES = ("cue", "end", "stopped", "rating", "block")
class Recorder:
    """Writes every block as it arrives. If the computer stops halfway, what was written stays readable."""
    def __init__(self, source, person, which, seed=None, home=HOME, clock=time.monotonic, fast=1.):
        if not re.fullmatch(r"P\d{2}", person): raise ValueError("Use a code such as P01, never a name")
        seed = random.SystemRandom().randrange(2 ** 31) if seed is None else seed; self.source, self.clock = source, clock; self.plan = schedule(which, seed, fast); self.trials = {t["id"]: t for b in self.plan for t in b["trials"]}
        base = pathlib.Path(home) / ("simulated" if source.simulated else "real") / f"{person}_{time.strftime('%Y%m%d_%H%M%S')}_{which}"; self.dir = next(d for d in (base.with_name(base.name + s) for s in ("", *(f"_{i}" for i in range(2, 100)))) if not d.exists()); self.dir.mkdir(parents=True)
        self.info = dict(person=person, session=which, simulated=source.simulated, sensors=source.names, samples_per_second=source.fs, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seed=seed, fast=fast, headset_delay=None, complete=False, code_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), schedule=self.plan); self.save()
        self.raw, self.table, self.log = open(self.dir / "samples.f32", "wb"), open(self.dir / "blocks.csv", "w", newline=""), open(self.dir / "events.jsonl", "w"); self.csv = csv.writer(self.table); self.csv.writerow(["start", "count", "arrived"])
        self.lock = threading.Lock(); self.next = None; self.lost = self.total = 0; self.last = clock(); self.flushed = 0; self.recent = np.zeros((len(source.names), 0)); self.error = None; self.closed = False
    def save(self): t = self.dir / "session.part"; t.write_text(json.dumps(self.info, indent=1) + "\n"); t.replace(self.dir / "session.json")
    def add(self, b):
        now = self.clock()
        with self.lock:
            if self.closed: return
            if list(b.names) != self.info["sensors"] or b.fs != self.info["samples_per_second"]: raise RuntimeError("The headset changed its sensors or speed")
            if self.next is not None and b.start < self.next: raise RuntimeError("The headset restarted")
            if self.next is not None: self.lost += b.start - self.next
            n = b.data.shape[1]; self.next = b.start + n; self.total += n; self.last = now; self.raw.write(np.asarray(b.data, "<f4").T.tobytes()); self.csv.writerow([b.start, n, f"{now:.6f}"]); self.recent = np.concatenate([self.recent, b.data], 1)[:, -int(4 * b.fs):]
            if now - self.flushed > 1: self.raw.flush(); self.table.flush(); self.flushed = now
    def event(self, phase, at, trial=None, value=None, rtt=None):
        """at: when it happened, on this computer's steady clock. Anything that can't be right is refused, not stored."""
        now = self.clock()
        if phase not in PHASES or not isinstance(at, (int, float)) or not abs(at - now) < 10 or (phase in PHASES[:3] and trial not in self.trials) or (phase == "rating" and value not in (1, 2, 3, 4, 5)): raise ValueError("event refused")
        with self.lock:
            if self.closed: raise ValueError("the session is over")
            self.log.write(json.dumps(dict(phase=phase, trial=trial, at=round(at, 6), value=value, received=round(now, 6), rtt=rtt)) + "\n"); self.log.flush()
        if phase == "cue" and hasattr(self.source, "tell"): t = self.trials[trial]; self.source.tell(t["kind"], t["side"], at, at + t["seconds"])
    def run(self):
        try:
            for b in self.source.blocks():
                self.add(b)
                if self.closed: break
        except Exception as e: self.error = str(e)
    def start(self): self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start(); return self
    def status(self):
        with self.lock: x = self.recent.copy()
        return dict(seconds=self.total / self.info["samples_per_second"], silent=self.clock() - self.last, lost=self.lost / max(1, self.lost + self.total), error=self.error, sensors=quality(x, self.info["samples_per_second"], self.info["sensors"]))
    def finish(self, complete):
        with self.lock:
            if self.closed: return self.dir
            self.closed = True; [f.close() for f in (self.raw, self.table, self.log)]
        getattr(self.source, "stop", threading.Event()).set(); files = ("samples.f32", "blocks.csv", "events.jsonl"); self.info |= dict(complete=complete, error=self.error, sha256={f: hashlib.sha256((self.dir / f).read_bytes()).hexdigest() for f in files}); self.save(); [(self.dir / f).chmod(0o444) for f in (*files, "session.json")]; return self.dir

# ---------- signal check ----------
def quality(x, fs, names):
    """A rough word per sensor from the last few seconds. The limits are rules of thumb, to be revisited with a real headset."""
    if x.shape[1] < 2 * fs: return [dict(name=n, state="Waiting", trace=[]) for n in names]
    y = sosfiltfilt(butter(2, (1, 40), "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1); sd = y.std(1); hum = np.abs(np.fft.rfft((x - x.mean(1, keepdims=True)) * np.hanning(x.shape[1]), axis=1)); f = np.fft.rfftfreq(x.shape[1], 1 / fs); band = lambda a, b: np.sqrt((hum[:, (f >= a) & (f < b)] ** 2).sum(1)); mains = band(58, 62) > 5 * band(2, 40); step = max(1, int(fs // 50))
    return [dict(name=n, state="Flat" if s < .5 else "Mains hum" if m else "Noisy" if s > 60 else "Good", trace=np.round(v[::step], 1).tolist()) for n, s, m, v in zip(names, sd, mains, y)]

# ---------- reading back ----------
def arrival_line(start, count, arrived, fs):
    """(a, b): sample i reached the computer at a + b * i when nothing held it up. Fitted to the quickest arrival in every 5 s, because delays only ever add time."""
    i = start + count - 1; late = arrived - i / fs; w = ((arrived - arrived[0]) // 5).astype(int); k = np.array([np.flatnonzero(w == j)[late[w == j].argmin()] for j in np.unique(w)])
    if len(k) < 3: return float(late.min()), 1 / fs
    s, c = np.polyfit(i[k] / 1e5, late[k], 1); s /= 1e5; return float(c + np.min(late - (c + s * i))), 1 / fs + s
def load_session(folder, delay=None):
    """x: sensors x samples with NaN where samples were lost. trials: one row per trial that began, with its first and last sample. delay: the headset's own fixed delay in seconds, once measured."""
    d = pathlib.Path(folder); info = json.loads((d / "session.json").read_text()); k = len(info["sensors"]); fs = info["samples_per_second"]
    for f, h in info.get("sha256", {}).items():
        if hashlib.sha256((d / f).read_bytes()).hexdigest() != h: raise RuntimeError(f"{f} has changed since it was recorded")
    rows = [r for r in (d / "blocks.csv").read_text().split("\n")[1:-1] if r.count(",") == 2]; B = np.array([[float(v) for v in r.split(",")] for r in rows]).reshape(-1, 3); raw = np.fromfile(d / "samples.f32", "<f4"); raw = raw[:len(raw) // k * k].reshape(-1, k)
    have = np.cumsum(B[:, 1]) <= len(raw); B = B[have]; assert len(B), "no samples were recorded"; start, count = B[:, 0].astype(int), B[:, 1].astype(int); first = start[0]; x = np.full((k, start[-1] + count[-1] - first), np.nan, np.float32); p = 0
    for s, n in zip(start - first, count): x[:, s:s + n] = raw[p:p + n].T; p += n
    a, b = arrival_line(start, count, B[:, 2], fs); known = info["headset_delay"] if delay is None else delay; where = lambda t: int(round((t + (known or 0) - a) / b)) - first; trials = {}
    plan = {t["id"]: dict(t, block=j) for j, q in enumerate(info["schedule"]) for t in q["trials"]}; events = [json.loads(l) for l in (d / "events.jsonl").read_text().split("\n")[:-1]]
    for e in events:
        if e["phase"] == "cue": trials[e["trial"]] = dict({q: plan[e["trial"]][q] for q in ("id", "kind", "side", "block")}, start=where(e["at"]), end=None, status="unfinished")
        elif e["phase"] in ("end", "stopped") and e["trial"] in trials: trials[e["trial"]] |= dict(end=where(e["at"]), status="done" if e["phase"] == "end" else "stopped")
    T = list(trials.values())
    for t in T: t["lost"] = float(np.isnan(x[0, max(0, t["start"]):t["end"]]).mean()) if t["end"] and t["end"] > max(0, t["start"]) else None
    late = B[:, 2] - (a + b * (start + count - 1)); return dict(x=x, fs=fs, names=info["sensors"], trials=T, ratings=[e["value"] for e in events if e["phase"] == "rating"], info=info, true_rate=1 / b, late_95=float(np.percentile(late, 95)), delay_known=known is not None)
def report(folder):
    s = load_session(folder); done = [t for t in s["trials"] if t["status"] == "done"]; n = lambda k, side=None: sum(t["kind"] == k and side in (None, t["side"]) for t in done)
    return dict(folder=str(folder), complete=s["info"]["complete"], simulated=s["info"]["simulated"], minutes=round(s["x"].shape[1] / s["fs"] / 60, 1), trials=len(done), stopped=len(s["trials"]) - len(done), left=n("imagine", "left") + n("squeeze", "left"), right=n("imagine", "right") + n("squeeze", "right"), listen=n("listen"), rest=n("rest"), lost_percent=round(float(np.isnan(s["x"][0]).mean() * 100), 2), true_rate=round(s["true_rate"], 3), late_95_ms=round(s["late_95"] * 1000, 1), headset_delay_measured=s["delay_known"])
def delay_from_pulses(folder, sensor, times, window=.4):
    """The headset's own fixed delay: how long after each known time a sharp pulse shows up in the recording. For the equipment day."""
    s = load_session(folder, 0.); d = pathlib.Path(folder); B = np.genfromtxt(d / "blocks.csv", delimiter=",", skip_header=1); a, b = arrival_line(B[:, 0].astype(int), B[:, 1].astype(int), B[:, 2], s["fs"]); x = np.abs(np.diff(np.nan_to_num(s["x"][s["names"].index(sensor)]))); out = []
    for t in times: i = int(round((t - a) / b - B[0, 0])); w = x[max(0, i - int(window * s["fs"])):i + int(window * s["fs"])]; out.append((max(0, i - int(window * s["fs"])) + int(np.flatnonzero(w > w.max() / 2)[0]) + 1 - i) * b)
    return float(np.median(out)), float(np.ptp(out))
