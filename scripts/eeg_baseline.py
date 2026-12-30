"""Preprocessing and FBCSP + shrinkage-LDA baseline for PhysioNet EEGMMIDB (development people only).

Settings are fixed in advance: docs/BASELINE_PLAN.md. Nothing here is tuned on scores.
"""
import hashlib, json, pathlib
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.covariance import ledoit_wolf
from audit_physionet_quality import DATA, read_edf

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / "configs/physionet_split.json").read_text())
FS, RUNS, SEED, N_FOLDS = 160, (4, 8, 12), 20261227, 10
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (26, 30)]
EYE_BANDS = [(1, 4), (4, 8)]
FILTER_ORDER = 4                       # scipy.signal.butter(4, band): causal, one pass
WINDOWS = {"post": (80, 400), "pre": (-320, 0)}  # samples from the cue: 0.5-2.5 s, and the 2 s before
FILTERS_PER_SIDE = 2                   # CSP: 2 per class, 4 per band
CHANNELS = ("Fc5 Fc3 Fc1 Fcz Fc2 Fc4 Fc6 C5 C3 C1 Cz C2 C4 C6 Cp5 Cp3 Cp1 Cpz Cp2 Cp4 Cp6 Fp1 Fpz Fp2 Af7 Af3 Afz Af4 Af8 "
            "F7 F5 F3 F1 Fz F2 F4 F6 F8 Ft7 Ft8 T7 T8 T9 T10 Tp7 Tp8 P7 P5 P3 P1 Pz P2 P4 P6 P8 Po7 Po3 Poz Po4 Po8 O1 Oz O2 Iz").split()
LAYOUTS = {"all64": CHANNELS, "unicorn": "Fz C3 Cz C4 Pz Po7 Oz Po8".split(), "motor8": "Fc3 Fc4 C3 Cz C4 Cp3 Cpz Cp4".split(),
           "front8": "Fp1 Fpz Fp2 Af7 Af3 Afz Af4 Af8".split(), "back8": "Po7 Po3 Poz Po4 Po8 O1 Oz O2".split()}

# ---------- data ----------
def load_person(person):
    """Raw runs for one DEVELOPMENT person: [(signal in microvolts, cue samples, labels 0=left 1=right)]."""
    if person not in SPLIT["development"]: raise PermissionError(f"{person} is not a development participant")
    out = []
    for r in RUNS:
        h, x, ann = read_edf(DATA / person / f"{person}R{r:02d}.edf")
        assert [l.rstrip(".") for l in h["label"][:-1]] == CHANNELS and x.shape[1] == h["nrec"] * FS
        same = np.all(np.diff(x, axis=1) == 0, axis=0); end = x.shape[1]
        while same[end - 2]: end -= 1          # trim constant padding at the end of the run
        t = [(round(o * FS), int(c == "T2")) for o, _, c in ann if c != "T0"]
        assert len(t) == 15 and t[-1][0] + WINDOWS["post"][1] <= end
        out.append((x[:, :end], [c for c, _ in t], [l for _, l in t]))
    return out

def window_covariances(x, cues, window, bands):
    """Covariance per trial and band after causal filtering: (trials, bands, 64, 64).
    The 64-electrode average is removed here; to_layout() replaces it with the layout's own average."""
    x = x - x.mean(0); lo, hi = WINDOWS[window]; out = np.empty((len(cues), len(bands), len(x), len(x)))
    for b, band in enumerate(bands):
        sos = butter(FILTER_ORDER, band, "bandpass", fs=FS, output="sos")
        y, _ = sosfilt(sos, x, axis=1, zi=sosfilt_zi(sos)[:, None, :] * x[:, :1][None])  # start-up uses the first sample only
        for i, c in enumerate(cues):
            assert c + lo >= 0; s = y[:, c + lo:c + hi]; assert s.shape[1] == hi - lo; out[i, b] = s @ s.T / s.shape[1]
    return out

def to_layout(C, name):
    """Keep the layout's electrodes, re-reference to their own average, scale each covariance by its total power."""
    ix = [CHANNELS.index(c) for c in LAYOUTS[name]]; n = len(ix); A = np.eye(n) - 1 / n
    C = A @ C[..., ix, :][..., ix] @ A
    return C / np.trace(C, axis1=-2, axis2=-1)[..., None, None]

# ---------- folds and weights ----------
def make_folds():
    ranked = sorted(SPLIT["development"], key=lambda p: hashlib.sha256(f"baseline_v1:{SEED}:{p}".encode()).hexdigest())
    return [sorted(ranked[i::N_FOLDS]) for i in range(N_FOLDS)]

def weights(y, who):
    """Every person-by-class cell gets equal total weight; weights sum to 1."""
    _, cell, n = np.unique(np.char.add(np.asarray(who, str), np.char.add("|", np.asarray(y).astype(str))), return_inverse=True, return_counts=True)
    w = 1 / n[cell]; return w / w.sum()

def shuffle_within(y, who, rng):
    y = y.copy()
    for p in np.unique(who): i = np.flatnonzero(who == p); y[i] = y[rng.permutation(i)]
    return y

def shuffle_pairs(y, who, first, rng):
    """Shuffle first-of-pair labels within each person, then rebuild second-of-pair labels as the opposite, keeping the real trial design.
    Trials must be in recording order."""
    z = y.copy(); z[first] = shuffle_within(y[first], who[first], rng); i = np.flatnonzero(~first); z[i] = 1 - z[i - 1]
    return z

# ---------- model ----------
def csp(A, B):
    """Filters separating mean covariances A and B; directions without power (from re-referencing) are dropped."""
    d, U = eigh(A + B); keep = d > d[-1] * 1e-8; W = U[:, keep] / np.sqrt(d[keep]); _, V = eigh(W.T @ A @ W)
    k = FILTERS_PER_SIDE; return (W @ np.concatenate([V[:, :k], V[:, -k:]], 1)).T

def features(X, F):
    """Log power. F: (sets, bands, filters, electrodes) -> (trials, sets*bands*filters)."""
    return np.log(np.einsum("sbfi,tbij,sbfj->tsbf", F, X, F, optimize=True)).reshape(len(X), -1)

def fit(X, y, who, k, use):
    """Fit on the trials in the boolean mask `use` only. X is passed whole to avoid copying it; other trials get weight zero."""
    W = np.zeros((k, len(X))); yu = y[use]; w = weights(yu, who[use]); W[yu, np.flatnonzero(use)] = w
    M = (W / W.sum(1, keepdims=True) @ X.reshape(len(X), -1)).reshape(k, *X.shape[1:]); y = yu
    pairs = [(0, 1)] if k == 2 else [(c, None) for c in range(k)]    # two classes, or one versus the rest
    other = lambda c, d: M[d] if d is not None else (M.sum(0) - M[c]) / (k - 1)
    F = np.stack([[csp(M[c][b], other(c, d)[b]) for b in range(X.shape[1])] for c, d in pairs])
    Z = features(X, F)[use]; mu = w @ Z; sd = np.sqrt(w @ (Z - mu) ** 2); Z = (Z - mu) / sd
    m = np.stack([w[y == c] @ Z[y == c] / w[y == c].sum() for c in range(k)])
    S, shrink = ledoit_wolf((Z - m[y]) * np.sqrt(w * len(w))[:, None], assume_centered=True)
    coef = np.linalg.solve(S, m.T).T
    return dict(F=F, mu=mu, sd=sd, coef=coef, bias=-.5 * (coef * m).sum(1), shrink=float(shrink))   # equal priors

def predict(model, X): return np.argmax((features(X, model["F"]) - model["mu"]) / model["sd"] @ model["coef"].T + model["bias"], 1)

def cross_validate(X, y, who, folds, k, train=None, test=None):
    """Person-grouped CV. train/test: optional masks choosing which trials may be fitted or scored. Unscored trials return -1."""
    train = np.ones(len(y), bool) if train is None else train; test = np.ones(len(y), bool) if test is None else test
    out = np.full(len(y), -1)
    for f in folds:
        held = np.isin(who, f); a, b = ~held & train, held & test
        if b.any(): out[b] = predict(fit(X, y, who, k, a), X[b])
    return out

def person_scores(y, pred, who, k):
    s = {}
    for p in np.unique(who):
        i = (who == p) & (pred >= 0); r = [float((pred[i & (y == c)] == c).mean()) for c in range(k)]
        s[str(p)] = dict(balanced=float(np.mean(r)), recall=r, n=[int((i & (y == c)).sum()) for c in range(k)])
    return s
