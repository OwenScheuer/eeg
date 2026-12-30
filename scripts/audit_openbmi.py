"""OpenBMI development data-quality audit (docs/OPENBMI_PLAN.md, stage 4). Labels are used only for counting, order and timing.
No signal measure compares left with right. Output: results/openbmi_audit/. Two workers, low priority."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, json, multiprocessing as mp, sys, time
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import openbmi as ob

OUT = ob.ROOT / "results/openbmi_audit"; MOVE = "FC3 FC4 C3 Cz C4 CP3 CPz CP4".split()
EYE = [("AF7", "AF8"), ("F7", "F8"), ("Fp1", "Fp2")]
band = lambda x, lo, hi: sosfiltfilt(butter(4, (lo, hi), "bandpass", fs=ob.FS, output="sos"), x, axis=-1)   # two-way filter: descriptive only, never for decoding

def signal(r):
    x, t = r["x"], r["cues"]; out = {}
    out["finite"] = bool(np.isfinite(x).all()); out["seconds"] = x.shape[1] / ob.FS
    out["flat_channels"] = [r["names"][i] for i in np.flatnonzero(x.std(1) < .1)]
    out["repeat_fraction_max"] = float((np.diff(x, axis=1) == 0).mean(1).max())                          # stuck or clipped stretches
    seg = x[:, max(0, t[0] - 3000):t[-1] + 4000]; seg = seg - seg.mean(1, keepdims=True); f, P = welch(seg, ob.FS, nperseg=2000, axis=1)
    amp = lambda lo, hi: np.sqrt(P[:, (f >= lo) & (f <= hi)].sum(1) * (f[1] - f[0])); mu = amp(8, 30); med = np.median(mu); ratio = mu / med
    out["band_uV"] = float(med); out["flagged"] = {r["names"][i]: round(float(ratio[i]), 2) for i in np.flatnonzero((ratio > 3) | (ratio < 1 / 3))}
    line = amp(58, 62); out["line_over_band_move"] = float(np.median([line[r["names"].index(c)] / mu[r["names"].index(c)] for c in MOVE])); out["muscle_30_58_over_band"] = float(np.median(amp(30, 58) / mu))
    out["high_edge_hz"] = float(f[np.flatnonzero(np.median(P, 0) > np.median(P, 0)[(f > 35) & (f < 45)].mean() * 1e-3)[-1]])        # where the spectrum falls away: a hardware low-pass
    C = np.corrcoef(seg[:, ::10]); np.fill_diagonal(C, 0); i, j = np.where(np.triu(C) > .999); out["near_identical"] = [f"{r['names'][a]}-{r['names'][b]}" for a, b in zip(i, j)]
    m = [r["names"].index(c) for c in MOVE]; y = x[m] - x[m].mean(0); y = band(y, 8, 30); peak = np.array([np.abs(y[:, c + 500:c + 2500]).max() for c in t]); out["trials_over_100uV"] = int((peak > 100).sum())
    e = band(r["emg"], 20, 58); g = lambda a, b: np.array([[np.log(e[k, c + a:c + b].var() + 1e-12) for k in range(len(e))] for c in t]); out["emg_log_change_cue_vs_before"] = np.median(g(500, 2500) - g(-2000, 0), 0).round(3).tolist()
    return out

def structure(r):
    t, y = r["cues"], r["y"]; d = np.diff(t) / ob.FS
    pick = [0, 37, 99]; same = all(np.allclose(r["smt"][:, k].T, r["x"][:, t[k]:t[k] + 4000]) for k in pick if k < len(t))
    return dict(rate=r["fs"], channels_ok=r["names"] == ob.CHANNELS, trials=len(t), left=int((y == 0).sum()), right=int((y == 1).sum()), codes_ok=bool(((r["codes"] == 1) == (y == 1)).all()), epochs_start_at_cue=bool(same),
        gap_min=float(d.min()), gap_median=float(np.median(d)), gap_max=float(d.max()), first_cue=float(t[0] / ob.FS), after_last=float((r["x"].shape[1] - t[-1]) / ob.FS), sequence="".join("LR"[k] for k in y), rest_seconds=[r["pre"].shape[1] / ob.FS, r["post"].shape[1] / ob.FS])

def artifacts(p, s):
    """How strongly a deliberate side-to-side eye movement shows up, against the resting stretch before the task. Descriptive."""
    r = ob.load(p, s, "artifact"); ix = r["names"].index; m = [ix(c) for c in MOVE]; out = dict(classes=r["classes"], channels_ok=r["names"] == ob.CHANNELS, trials=len(r["cues"]))
    for lo, hi, tag in ((.5, 4, "slow"), (8, 30, "band")):
        y = r["x"] - r["x"].mean(1, keepdims=True); mv = band(y[m] - y[m].mean(0), lo, hi); ey = band(np.stack([y[ix(a)] - y[ix(b)] for a, b in EYE]), lo, hi)
        for k, c in zip(r["classes"], r["cues"]): out[f"{tag}:{k}"] = dict(eye=float(ey[:, c:c + 10000].std(1).mean()), move=float(mv[:, c:c + 10000].std(1).mean()))
    return out

def one(a):
    p, s = a; t0 = time.time(); r = ob.load(p, s, "train"); out = dict(person=p, session=s, offline=structure(r) | signal(r), digest=hashlib.sha256(np.ascontiguousarray(r["x"][:, 50000:60000])).hexdigest()); del r
    q = ob.load(p, s, "test"); out["online"] = structure(q); del q      # counted only; the online phase is not used for decoding
    out["artifact"] = artifacts(p, s); out["took"] = round(time.time() - t0, 1); return out

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); jobs = [(p, s) for p in ob.SPLIT["development"] for s in ob.SESSIONS]
    if "--one" in sys.argv: print(json.dumps(one(tuple([sys.argv[sys.argv.index("--one") + 1], 1])), indent=1)); sys.exit()
    with mp.Pool(2) as pool: rows = list(pool.imap(one, jobs))
    json.dump(rows, open(OUT / "recordings.json", "w"), indent=1); print(len(rows), "recordings audited")
