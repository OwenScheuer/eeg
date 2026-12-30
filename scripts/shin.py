"""Guarded loader for Shin2022 (NEMAR nm000315), original BCI2000 files. Development people only (configs/shin_split.json)."""
import json, pathlib, re
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]; DATA, SPLIT = ROOT / "data/shin2022", json.loads((ROOT / "configs/shin_split.json").read_text()); FS = 250
RUNS = "BW30 BW60 BW90 BW120 CV200 CV250 CV300 CV350 NT0 NT24 NT48".split()
# 3 5 6 7 8 9 10 11 13 follow from the online filter in every header plus the paper's text. The rest is the maker's usual order, not stated anywhere: see docs/SHIN_AUDIT.md
CHANNELS = "Fp1 Fp2 F3 Fz F4 T7 C3 Cz C4 T8 P3 Pz P4 PO7 PO8 Oz".split(); CONFIRMED = "F3 F4 T7 C3 Cz C4 T8 P3 P4".split()

def path(person, run):
    """Refuses anyone outside the development list before a file name even exists."""
    if person not in SPLIT["development"] or person in SPLIT["holdout"]: raise PermissionError(f"{person} is not a Shin2022 development participant")
    assert run in RUNS; f = list(DATA.glob(f"S{int(person[1:]):02d}_*/*/{run[:2]}/{run}.dat")); assert len(f) == 1; return f[0]
def header(b):
    n = int(re.search(rb"HeaderLen= *(\d+)", b[:300])[1]); h = b[:n].decode("latin1"); lines = h.replace("\r", "").split("\n"); k = lines.index("[ Parameter Definition ]") if "[ Parameter Definition ]" in lines else next(i for i, l in enumerate(lines) if l.startswith("[ Parameter Definition"))
    states = {m[1]: tuple(map(int, m.groups()[1:])) for l in lines[:k] if (m := re.match(r"(\w+) (\d+) (\d+) (\d+) (\d+)\s*$", l))}; par = {m[1]: m[2].split(" //")[0].strip() for l in lines[k:] if (m := re.match(r"\S+ \S+ (\w+)= ?(.*)", l))}
    top = dict(re.findall(r"(\w+)= *(\S+)", lines[0])); return n, top, states, par
def load(person, run):
    """x: microvolts, (16, samples). states: one integer array per BCI2000 state. par: the header's parameters as text."""
    b = path(person, run).read_bytes(); n, top, spec, par = header(b); assert top["DataFormat"] == "float32" and top["SourceCh"] == "16"; s = int(top["StatevectorLen"]); d = np.frombuffer(b, np.uint8, offset=n); w = 64 + s; extra = len(d) % w; d = d[:len(d) - extra].reshape(-1, w)
    x = d[:, :64].copy().view("<f4").T.astype(float); v = d[:, 64:]
    def state(name): bits, _, byte, bit = spec[name]; m = (bit + bits + 7) // 8; q = sum(v[:, byte + i].astype(np.uint64) << np.uint64(8 * i) for i in range(m)); return ((q >> np.uint64(bit)) & np.uint64(2 ** bits - 1)).astype(np.int64)
    return dict(x=x, states={k: state(k) for k in spec if not k.startswith("__")}, par=par, extra_bytes=extra)
def trials(r):
    """One row per trial: target 0=left 1=right (from its side on the screen), target shown, cursor starts, cursor ends, trial ends (sample numbers), result."""
    t, f, q = (r["states"][k] for k in ("TargetCode", "Feedback", "ResultCode")); T = r["par"]["Targets"].split("}")[1].split(); side = {i + 1: int(float(T[6 * i]) > 50) for i in range(len(T) // 6)}
    e = np.flatnonzero(np.diff(np.r_[0, t, 0])); out = []
    for a, b in zip(e[:-1], e[1:]):
        if t[a] == 0: continue
        g = np.flatnonzero(f[a:b]) + a; out.append(dict(code=int(t[a]), y=side[int(t[a])], shown=int(a), start=int(g[0]) if len(g) else -1, stop=int(g[-1]) + 1 if len(g) else -1, end=int(b), result=int(q[a:b].max()), one_block=bool(len(g) and (np.diff(g) == 1).all())))
    return out
