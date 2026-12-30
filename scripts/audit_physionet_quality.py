"""Data-quality audit of the PhysioNet DEVELOPMENT participants. Read-only.

Reads headers, annotations and signals. Signal metrics are computed over whole runs WITHOUT using
left/right labels, so nothing here compares brain activity between classes. Labels are used only to
count trials and check timing. No filtering, cleaning, exclusion or modelling.
Usage: .venv/bin/python scripts/audit_physionet_quality.py
"""
import csv, hashlib, json, multiprocessing as mp, pathlib, re, struct
import numpy as np
from scipy.signal import welch

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data/eegmmidb_v1.0.0", ROOT / "results/quality_audit"
SPLIT = json.loads((ROOT / "configs/physionet_split.json").read_text())
DEV = SPLIT["development"]
assert len(DEV) == 83 and not set(DEV) & set(SPLIT["holdout"] + SPLIT["excluded"])

def read_edf(path):
    """Return header dict, signals in microvolts (channels x samples), annotations [(onset, dur, code)]."""
    b = path.read_bytes(); nrec, ns = int(b[236:244]), int(b[252:256]); o, h = 256, {}
    for k, w in (("label",16),("transducer",80),("unit",8),("pmin",8),("pmax",8),("dmin",8),("dmax",8),("prefilter",80),("n",8),("res",32)):
        h[k] = [b[o+i*w:o+(i+1)*w].decode("latin1").strip() for i in range(ns)]; o += ns * w
    n = list(map(int, h["n"])); h["nrec"], h["recdur"], h["start"] = nrec, float(b[244:252]), b[168:184].decode("latin1")
    raw = np.frombuffer(b, "<i2", offset=o); h["complete"] = raw.size == nrec * sum(n)
    raw = raw.reshape(nrec, sum(n)); assert h["label"][-1] == "EDF Annotations" and len(set(n[:-1])) == 1
    dig = raw[:, :n[0]*(ns-1)].reshape(nrec, ns-1, n[0]).transpose(1, 0, 2).reshape(ns-1, -1)
    f = lambda k: np.array(h[k][:-1], float)[:, None]
    sig = (dig - f("dmin")) * (f("pmax") - f("pmin")) / (f("dmax") - f("dmin")) + f("pmin")
    ann = []
    for r in raw[:, n[0]*(ns-1):]:
        for tal in r.tobytes().split(b"\x00"):
            m = re.match(rb"([+-][\d.]+)(?:\x15([\d.]+))?\x14(.+?)\x14?$", tal, re.S)
            if m and m[3].strip(b"\x14"): ann.append((float(m[1]), float(m[2] or 0), m[3].strip(b"\x14").decode()))
    return h, sig, ann

def read_event(path):
    """Minimal WFDB annotation reader: returns [(sample, text)]."""
    b = path.read_bytes(); i = t = 0; out = []
    while i + 1 < len(b):
        w = struct.unpack_from("<H", b, i)[0]; i += 2; a, v = w >> 10, w & 1023
        if w == 0: break
        if a == 59: hi, lo = struct.unpack_from("<HH", b, i); i += 4; s = hi << 16 | lo; t += s - (1 << 32) if s >> 31 else s
        elif a == 63: out[-1][1] = b[i:i+v].decode("latin1").strip("\x00 "); i += v + (v & 1)
        elif a in (60, 61, 62): pass
        else: t += v; out.append([t, ""])
    return [(s, x) for s, x in out if re.match(r"T\d", x)]

def one(job):
    s, r = job; p = DATA / s / f"{s}R{r:02d}.edf"; h, x, ann = read_edf(p); fs = int(h["n"][0]) / h["recdur"]
    N = x.shape[1]; ev = read_event(p.with_name(p.name + ".event")); code = [a[2] for a in ann]; on = np.array([a[0] for a in ann]); du = np.array([a[1] for a in ann])
    same = np.all(np.diff(x, axis=1) == 0, axis=0); tail = 0
    while tail < same.size and same[-1 - tail]: tail += 1
    good = x[:, :N - tail] if tail < N - fs else x
    k = int(fs); blocks = good[:, :good.shape[1]//k*k].reshape(len(x), -1, k); sd = blocks.std(2); ptp = np.ptp(blocks, axis=2)
    f, P = welch(good, fs, nperseg=2*k); band = lambda a, c: P[:, (f >= a) & (f <= c)].mean(1)
    amp = lambda a, c: np.sqrt(P[:, (f >= a) & (f < c)].sum(1) * (f[1] - f[0]))  # microvolts RMS, measured from the spectrum
    bands = np.stack([amp(1,4), amp(8,30), amp(30,58), amp(58,62)], 1)
    c = np.corrcoef(good - good.mean(0)); iu = np.triu_indices(len(x), 1)
    row = dict(person=s, run=r, fs=fs, channels=len(x), seconds=N/fs, start=h["start"], complete=h["complete"], labels_hash=hashlib.md5("|".join(h["label"]).encode()).hexdigest()[:8],
        units="/".join(sorted(set(h["unit"][:-1]))), prefilter="/".join(sorted(set(h["prefilter"][:-1]))),
        T0=code.count("T0"), T1=code.count("T1"), T2=code.count("T2"), other=len(code)-sum(code.count(q) for q in ("T0","T1","T2")),
        starts_T0=code[0] == "T0" if code else None, alternates=all((a == "T0") != (b == "T0") for a, b in zip(code, code[1:])), ends_with=code[-1] if code else None,
        task_min=min([d for d, q in zip(du, code) if q != "T0"], default=None), task_max=max([d for d, q in zip(du, code) if q != "T0"], default=None),
        rest_min=min([d for d, q in zip(du, code) if q == "T0"], default=None), rest_max=max([d for d, q in zip(du, code) if q == "T0"], default=None),
        max_gap=float(np.abs(on[1:] - (on + du)[:-1]).max()) if len(on) > 1 else 0, unlabelled_end=N/fs - float((on + du)[-1]) if len(on) else None,
        event_match=[(round(a[0]*fs), a[2]) for a in ann] == [(q, w[:2]) for q, w in ev],
        constant_tail_s=tail/fs, constant_samples_before_tail=int(same[:max(0, same.size - tail)].sum()), clipped=int((np.abs(x) >= 8091).sum()),
        rail_fraction=float((ptp > 200).mean()), median_sd=float(np.median(sd)), top_corr=float(c[iu].max()), n_corr_999=int((c[iu] > .999).sum()),
        line60=float(np.median(band(59,61) / ((band(52,57) + band(63,68)) / 2))), sig_hash=hashlib.sha256(x.tobytes()).hexdigest())
    row['identical_channel_pairs'] = int(sum(np.array_equal(x[i], x[j]) for i, j in zip(*iu) if c[i, j] > .9999999))
    return row, np.median(sd, 1), (ptp > 200).mean(1), bands, band(59,61) / ((band(52,57)+band(63,68))/2), [str(l).rstrip(".") for l in h["label"][:-1]], list(zip(on, du, code))

if __name__ == "__main__":
    jobs = [(s, r) for s in DEV for r in range(1, 15)]
    with mp.Pool(6) as pool: res = pool.map(one, jobs, chunksize=8)
    rows = [r[0] for r in res]
    with open(OUT / "runs.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT / "channels.npz", person=[r["person"] for r in rows], run=[r["run"] for r in rows], channel=res[0][5],
        median_sd=np.array([r[1] for r in res]), over200=np.array([r[2] for r in res]), bands=np.array([r[3] for r in res]), line60=np.array([r[4] for r in res]))
    json.dump({f'{r[0]["person"]}R{r[0]["run"]:02d}': r[6] for r in res}, open(OUT / "annotations.json", "w"))
    print(len(rows), "runs from", len({r["person"] for r in rows}), "development people")
