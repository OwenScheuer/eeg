"""Live decoder: samples in, left / right / rest / uncertain out. Five separate pieces (docs/LIVE_REPLAY_PLAN.md):
Source -> Signal -> Decoder -> Decision -> display. Only a Source knows where samples come from; a headset needs a new Source and nothing else.
The decoder is given samples, times and sensor names. It has no way to receive labels, cue times or later samples."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import eeg_baseline as eb
from run_calibration import whiten

FS, HOP, SPAN = 160, 20, 16                   # an update every 20 samples (1/8 s); each window is the last 16 steps (2 s)
WIN, PRIOR = HOP * SPAN, 10                   # alignment: the population average counts as ten 2-second windows, as before
DWELL, OFF_MOVE, OFF_HAND = 4, .25, .5        # switch on after 4 steady updates (1/2 s); lower levels for switching off
REST, UNCERTAIN, LEFT, RIGHT = 0, 1, 2, 3; NAMES = ["rest", "uncertain", "left", "right"]

# ---------- 1. source ----------
@dataclass
class Block:
    data: np.ndarray                          # sensors x samples, in microvolts
    names: list                               # sensor names, one per row
    fs: float                                 # samples per second
    start: int                                # number of the first sample since the stream began; a jump means lost samples
class ReplaySource:
    """Plays a recording in blocks. sizes: samples per block, one number or a list that repeats. lost: [(from, to)] sample ranges that never arrive."""
    def __init__(self, x, names, fs=FS, sizes=8, lost=()): self.x, self.names, self.fs, self.sizes, self.lost = x, list(names), fs, np.atleast_1d(sizes), lost
    def __iter__(self):
        i, k, n = 0, 0, self.x.shape[1]
        while i < n:
            j = min(n, i + int(self.sizes[k % len(self.sizes)])); k += 1; keep = np.ones(j - i, bool)
            for a, b in self.lost: keep[max(0, a - i):max(0, b - i)] = False
            for run in np.split(np.arange(i, j), np.flatnonzero(np.diff(keep.astype(int))) + 1):
                if keep[run[0] - i]: yield Block(self.x[:, run], self.names, self.fs, int(run[0]))
            i = j

# ---------- 2. signal ----------
class Resampler:
    """Any rate down to 160 per second using past samples only: low-pass, then a straight line between neighbouring samples."""
    def __init__(self, fs): self.fs = fs; self.sos = butter(4, 60, fs=fs, output="sos") if fs != FS else None; self.z = self.last = None; self.next = 0
    def __call__(self, x, start):
        if self.sos is None: return x, start
        if self.z is None: self.z = sosfilt_zi(self.sos)[:, None, :] * x[:, :1][None]; self.next = int(np.ceil(start * FS / self.fs - 1e-9))
        y, self.z = sosfilt(self.sos, x, axis=1, zi=self.z); t0 = start
        if self.last is not None: y = np.concatenate([self.last, y], 1); t0 = start - 1
        self.last = y[:, -1:]; end = int(np.floor((t0 + y.shape[1] - 1) * FS / self.fs + 1e-9)); k = np.arange(self.next, end + 1); first = self.next; self.next = max(self.next, end + 1)
        p = k * self.fs / FS - t0; i = np.clip(p.astype(int), 0, y.shape[1] - 1); j = np.minimum(i + 1, y.shape[1] - 1); f = p - i; return y[:, i] * (1 - f) + y[:, j] * f, first
class Signal:
    """Mixes sensors, filters each band forward in time, and gives one covariance per band for the last 2 seconds, 8 times a second."""
    def __init__(self, A): self.A = A; self.sos = [butter(eb.FILTER_ORDER, b, "bandpass", fs=FS, output="sos") for b in eb.BANDS]; self.reset()
    def reset(self): self.z = None; self.buf = None; self.steps = deque(maxlen=SPAN)
    def __call__(self, x, start):
        """x: chosen sensors x samples. Yields (sample number just after the window, covariance)."""
        x = self.A @ x
        if self.z is None: self.z = [sosfilt_zi(s)[:, None, :] * x[:, :1][None] for s in self.sos]
        y = []
        for b, s in enumerate(self.sos): f, self.z[b] = sosfilt(s, x, axis=1, zi=self.z[b]); y.append(f)
        y = np.stack(y); held = 0 if self.buf is None else self.buf.shape[2]; y = y if self.buf is None else np.concatenate([self.buf, y], 2); i = 0
        while y.shape[2] - i >= HOP:
            s = np.ascontiguousarray(y[:, :, i:i + HOP]); self.steps.append(s @ s.transpose(0, 2, 1)); i += HOP
            if len(self.steps) == SPAN: C = sum(self.steps) / WIN; yield start - held + i, C / np.trace(C, axis1=1, axis2=2)[:, None, None]
        self.buf = y[:, :, i:].copy()

# ---------- 3. decoder ----------
def readout(m, X): return (eb.features(X, m["F"]) - m["mu"]) / m["sd"] @ (m["coef"][1] - m["coef"][0]) + (m["bias"][1] - m["bias"][0])
class Decoder:
    """Two aligned LDAs. Alignment is the person's average window so far, leaving out windows that overlap the current one. No labels, no trial times."""
    def __init__(self, model): self.m = model; self.total = np.zeros_like(model["pop"]); self.n = 0; self.wait = deque()
    def new_stream(self):
        while self.wait: self.total += self.wait.popleft(); self.n += 1
    def reference(self): return (PRIOR * self.m["pop"] + self.total / SPAN) / (PRIOR + self.n / SPAN)
    def __call__(self, C):
        if len(self.wait) == SPAN: self.total += self.wait.popleft(); self.n += 1
        X = whiten(C[None], self.reference()[None]); self.wait.append(C); return float(readout(self.m["move"], X)[0]), float(readout(self.m["hand"], X)[0])

# ---------- 4. decision ----------
def fresh(shape=()): return dict(m=np.full(shape, np.nan), h=np.zeros(shape), hand=np.zeros(shape, int), steady=np.zeros(shape, int), on=np.zeros(shape, int))
def decide(s, move, hand, p):
    """One update. s: state from fresh() or the last call. p: half_life in seconds, move and hand thresholds. Works on single values and on arrays. on: -1 left, +1 right, 0 off."""
    a = 1 - .5 ** (HOP / FS / p["half_life"]); new = np.isnan(s["m"]); m = np.where(new, move, s["m"] + a * (move - s["m"])); h = np.where(new, hand, s["h"] + a * (hand - s["h"])); side = np.where(h > 0, 1, -1)
    sure = (m > p["move"]) & (np.abs(h) > p["hand"]); steady = np.where(sure, np.where(side == s["hand"], s["steady"] + 1, 1), 0)
    stay = (s["on"] != 0) & (m > p["move"] - OFF_MOVE) & (h * s["on"] > p["hand"] * OFF_HAND); on = np.where(stay, s["on"], np.where((s["on"] == 0) & (steady >= DWELL), side, 0))
    steady = np.where((s["on"] != 0) & ~stay, 0, steady)      # after switching off, confidence has to build up again
    return dict(m=m, h=h, hand=np.where(sure, side, 0), steady=steady, on=on), np.where(on < 0, LEFT, np.where(on > 0, RIGHT, np.where(m < 0, REST, UNCERTAIN)))

# ---------- all together ----------
class Pipeline:
    """push(block) -> list of updates. Lost or broken samples clear the last 2 seconds and switch the hand off; what was learned about the person is kept."""
    def __init__(self, model): self.model = model; self.signal = Signal(model["A"]); self.decoder = Decoder(model); self.expect = None; self.clear()
    def clear(self): self.signal.reset(); self.state = fresh(); self.rate = None
    def new_stream(self): self.clear(); self.decoder.new_stream(); self.expect = None
    def push(self, b):
        ok = np.isfinite(b.data).all(0)
        if not ok.all():
            out = []
            for run in np.split(np.arange(len(ok)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if ok[run[0]]: out += self.push(Block(b.data[:, run], b.names, b.fs, b.start + int(run[0])))
            return out
        if self.expect is not None and b.start != self.expect: self.clear(); self.decoder.new_stream()
        self.expect = b.start + b.data.shape[1]; low = {n.lower(): i for i, n in enumerate(b.names)}; x = b.data[[low[n.lower()] for n in self.model["names"]]].astype(float)
        if self.rate is None: self.rate = Resampler(b.fs)
        x, start = self.rate(x, b.start); out = []
        if not x.shape[1]: return out
        for end, C in self.signal(x, start):
            move, hand = self.decoder(C); self.state, shown = decide(self.state, move, hand, self.model["settings"]); out.append(dict(end=end, move=move, hand=hand, m=float(self.state["m"]), h=float(self.state["h"]), on=int(self.state["on"]), shown=int(shown)))
        return out
