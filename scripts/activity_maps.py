"""For the demo's head picture only: how much each sensor's 8-30 Hz power changed on each first-of-pair trial.
Same recordings, causal filter and windows as the baseline. Value = 10*log10(power 0.5-2.5 s after the cue / power in the 2 s before it).
Descriptive. No model uses it. Development people only (eeg_baseline.load_person refuses anyone else)."""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import multiprocessing as mp, numpy as np
import eeg_baseline as eb

def one(p):
    out = []
    for x, cues, _ in eb.load_person(p):
        d = [np.diagonal(eb.window_covariances(x, cues[::2], w, [(8, 30)])[:, 0], axis1=1, axis2=2) for w in ("post", "pre")]
        out.append(10 * np.log10(d[0] / d[1]))
    return np.concatenate(out)

if __name__ == "__main__":
    with mp.Pool(2) as pool: A = np.concatenate(pool.map(one, eb.SPLIT["development"]))
    assert A.shape == (1992, 64) and np.isfinite(A).all()
    (eb.ROOT / "results/demo_activity").mkdir(exist_ok=True); np.save(eb.ROOT / "results/demo_activity/change_db.npy", A.astype(np.float32))
    y = np.array([l for p in eb.SPLIT["development"] for _, _, lab in eb.load_person(p) for l in lab[::2]])
    print("spread", np.percentile(A, [1, 5, 25, 50, 75, 95, 99]).round(1)); print("sensor  left  right (mean dB)")
    for c in ("C3", "Cz", "C4", "Cp3", "Cp4", "Oz", "Fpz"): i = eb.CHANNELS.index(c); print(c, A[y == 0, i].mean().round(2), A[y == 1, i].mean().round(2))
