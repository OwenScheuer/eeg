"""Stage 1 of the two-stage decoder: is the person imagining? (docs/TWO_STAGE_PLAN.md)
Live v1's rest-or-movement LDA plus one new kind of input: each sensor's 8-30 Hz strength compared with the person's own last 30 seconds.
Like live.py, this file is given samples, times and sensor names only."""
from collections import deque
import numpy as np
import eeg_baseline as eb, live
from run_calibration import whiten

MEMORY, NEED = 240, 40                        # updates of history: 30 s, and at least 5 s before the comparison counts

class Signal(live.Signal):
    """live.Signal, which divides out strength, plus the strength itself. Yields (sample number just after the window, covariance, log strength per sensor)."""
    def __call__(self, x, start):
        x = self.A @ x
        if self.z is None: self.z = [live.sosfilt_zi(s)[:, None, :] * x[:, :1][None] for s in self.sos]
        y = []
        for b, s in enumerate(self.sos): f, self.z[b] = live.sosfilt(s, x, axis=1, zi=self.z[b]); y.append(f)
        y = np.stack(y); held = 0 if self.buf is None else self.buf.shape[2]; y = y if self.buf is None else np.concatenate([self.buf, y], 2); i = 0
        while y.shape[2] - i >= live.HOP:
            s = np.ascontiguousarray(y[:, :, i:i + live.HOP]); self.steps.append(s @ s.transpose(0, 2, 1)); i += live.HOP
            if len(self.steps) == live.SPAN: C = sum(self.steps) / live.WIN; yield start - held + i, C / np.trace(C, axis1=1, axis2=2)[:, None, None], np.log(C.diagonal(axis1=1, axis2=2).sum(0))
        self.buf = y[:, :, i:].copy()

def score(m, X, rel):
    """LDA output, above 0 means imagining. A model fitted without strength (live v1's) ignores rel."""
    Z = eb.features(X, m["F"]); Z = Z if len(m["mu"]) == Z.shape[1] else np.concatenate([Z, rel], 1); return (Z - m["mu"]) / m["sd"] @ (m["coef"][1] - m["coef"][0]) + (m["bias"][1] - m["bias"][0])

class Decoder(live.Decoder):
    """Evidence for both stages. Alignment and strength history both leave out windows that overlap the current one."""
    def __init__(self, model): super().__init__(model); self.past = deque(maxlen=MEMORY); self.recent = deque()
    def new_stream(self): super().new_stream(); self.past.extend(self.recent); self.recent.clear()
    def __call__(self, C, strength):
        if len(self.recent) == live.SPAN: self.past.append(self.recent.popleft())
        rel = strength - np.mean(self.past, 0) if len(self.past) >= NEED else np.zeros_like(strength); self.recent.append(strength)
        if len(self.wait) == live.SPAN: self.total += self.wait.popleft(); self.n += 1
        X = whiten(C[None], self.reference()[None]); self.wait.append(C); return float(score(self.m["move"], X, rel[None])[0]), float(live.readout(self.m["hand"], X)[0])
