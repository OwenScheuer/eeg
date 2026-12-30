"""Two-stage live decoder: is the person imagining, and only then, which hand? (docs/TWO_STAGE_PLAN.md)
Every stage after the first uses the same pick(): evidence in, an answer or "not sure" out. A finger stage would be one more pick() that gathers only while a hand is chosen."""
import numpy as np
import live, detector
from live import Block, HOP, FS, DWELL, OFF_MOVE, REST, UNCERTAIN, LEFT, RIGHT

SIDE_UNCLEAR = 4; NAMES = live.NAMES + ["side unclear"]

def fresh_pick(shape, k): return dict(total=np.zeros((*shape, k)), n=np.zeros(shape, int), answer=np.zeros(shape, int))
def pick(s, evidence, gather, open_, threshold):
    """One update of a later stage. evidence: one score per choice (last axis). gather: the stage before is firing, so add evidence, otherwise forget it.
    open_: the stage before has answered, so this one may answer. The answer is 0 (not sure) or 1..k, given once the average lead of the best choice over the next exceeds the threshold, and kept until the stage before closes."""
    n = np.where(gather, s["n"] + 1, 0); total = np.where(gather[..., None], s["total"] + evidence, 0.); top = np.sort(total / np.maximum(n, 1)[..., None], -1); sure = top[..., -1] - top[..., -2] > threshold
    answer = np.where(~open_, 0, np.where(s["answer"] > 0, s["answer"], np.where(sure, total.argmax(-1) + 1, 0))); return dict(total=total, n=n, answer=answer)

def fresh(shape=()): return dict(m=np.full(shape, np.nan), steady=np.zeros(shape, int), open=np.zeros(shape, bool), hand=fresh_pick(shape, 2), on=np.zeros(shape, int))
def decide(s, move, hand, p):
    """One update. Stage 1 opens after 4 steady updates above its threshold and closes 0.25 below it. Stage 2 gathers hand evidence from the first of those steady updates."""
    a = 1 - .5 ** (HOP / FS / p["half_life"]); m = np.where(np.isnan(s["m"]), move, s["m"] + a * (move - s["m"])); sure = m > p["move"]; steady = np.where(sure, s["steady"] + 1, 0)
    open_ = np.where(s["open"], m > p["move"] - OFF_MOVE, steady >= DWELL); steady = np.where(s["open"] & ~open_, 0, steady)
    h = np.asarray(hand, float); q = pick(s["hand"], np.stack([-h / 2, h / 2], -1), sure | open_, open_, p["hand"]); on = np.where(q["answer"] == 1, -1, np.where(q["answer"] == 2, 1, 0))
    return dict(m=m, steady=steady, open=open_, hand=q, on=on), np.where(on < 0, LEFT, np.where(on > 0, RIGHT, np.where(open_, SIDE_UNCLEAR, np.where(m < 0, REST, UNCERTAIN))))

class Pipeline(live.Pipeline):
    """live.Pipeline with the new detector. model["decision"]: "two_stage", or "v1" for live v1's rule, used in the comparisons."""
    def __init__(self, model): self.rules = (fresh, decide) if model["decision"] == "two_stage" else (live.fresh, live.decide); super().__init__(model); self.signal = detector.Signal(model["A"]); self.decoder = detector.Decoder(model)
    def clear(self): self.signal.reset(); self.state = self.rules[0](); self.rate = None
    def push(self, b):
        ok = np.isfinite(b.data).all(0)
        if not ok.all():
            out = []
            for run in np.split(np.arange(len(ok)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if ok[run[0]]: out += self.push(Block(b.data[:, run], b.names, b.fs, b.start + int(run[0])))
            return out
        if self.expect is not None and b.start != self.expect: self.clear(); self.decoder.new_stream()
        self.expect = b.start + b.data.shape[1]; low = {n.lower(): i for i, n in enumerate(b.names)}; x = b.data[[low[n.lower()] for n in self.model["names"]]].astype(float)
        if self.rate is None: self.rate = live.Resampler(b.fs)
        x, start = self.rate(x, b.start); out = []
        if not x.shape[1]: return out
        for end, C, strength in self.signal(x, start):
            move, hand = self.decoder(C, strength); self.state, shown = self.rules[1](self.state, move, hand, self.model["settings"]); s = self.state
            lead = float(s["h"]) if "h" in s else float((s["hand"]["total"][..., 1] - s["hand"]["total"][..., 0]) / max(int(s["hand"]["n"]), 1))
            out.append(dict(end=end, move=move, hand=hand, m=float(s["m"]), h=lead, open=int(s.get("open", s["on"] != 0)), on=int(s["on"]), shown=int(shown)))
        return out
