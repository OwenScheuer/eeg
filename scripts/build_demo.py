"""Build demo/index.html, one self-contained page, from finished result folders. Reads results only; never opens EEG recordings.
To add a future model: give its run folder a predictions.csv in the same format and add a line to MODELS.
  build_demo.py [--results DIR] [--out FILE] [--rehearsal]
"""
import argparse, base64, csv, json, pathlib
import mne, numpy as np
import eeg_baseline as eb

ROOT = eb.ROOT
B = "baseline_v1"
LAYOUTS = {**eb.LAYOUTS, "eyes": "Af7 Af8 F7 F8 Fp1 Fp2".split()}
# (run folder, column in predictions.csv, key in summary.json, name, layout, what it is). All score the same first-of-pair trials.
MODELS = [
    (B, "lr_all64", "lr_all64", "All 64 sensors", "all64", "main"),
    (B, "lr_unicorn", "lr_unicorn", "Unicorn headset (8)", "unicorn", "headset"),
    (B, "lr_motor8", "lr_motor8", "Movement area (8)", "motor8", "headset"),
    ("eye_check_v1", "motor8_eyeclean", "motor8_eyeclean", "Movement area, eyes removed", "motor8", "headset"),
    ("eye_check_v1", "eye_only", "eye_only", "Eyes only", "eyes", "check"),
    (B, "lr_front8", "lr_front8", "Forehead (8)", "front8", "check"),
    (B, "lr_back8", "lr_back8", "Back of head (8)", "back8", "check"),
    (B, "lowfreq_front8", "lowfreq_front8", "Forehead, slow waves", "front8", "check"),
    (B, "lowfreq_all64", "lowfreq_all64", "All 64, slow waves", "all64", "check"),
    (B, "precue_all64", "precue_all64", "All 64, before the cue", "all64", "check"),
    (B, "lr_alltrials_all64", "lr_alltrials_all64:first", "All 64, more training", "all64", "extra"),
]

# Later runs: (run folder, model, name, what it needs). Scored on recordings 2 and 3 only, so they have their own chart.
P, E = "personalize_v1", "eegnet_v1"
STEPS = [(P, "base", "Starting model", 0), (P, "align", "Lined up (our standard)", 0), (P, "mlp", "Lined up, small network", 0), (E, "eegnet", "Lined up, EEGNet", 0),
         (P, "lda_pers", "Our standard, tuned to you", 1), (P, "mlp_pers", "Small network, tuned to you", 1), (E, "eegnet_ft", "EEGNet, tuned to you", 1), (P, "own", "Your first recording alone", 1)]

def steps(folder, run):
    s = json.loads((folder / "summary.json").read_text())["models"]; rows = [r for r in csv.DictReader(open(folder / "predictions.csv")) if int(r["trial"]) % 2 and r["run"] != "4"]; y, who = np.array([int(r["label"]) for r in rows]), np.array([r["person"] for r in rows]); out = []
    for key, name, personal in [x[1:] for x in STEPS if x[0] == run]:
        m = np.mean([v["balanced"] for v in eb.person_scores(y, np.array([int(r[f"motor8:{key}"]) for r in rows]), who, 2).values()]); k = f"motor8:{key}:later"; assert abs(m - s[k]["balanced"]) < 1e-9, k
        out.append(dict(name=name, personal=personal, standard=key == "align", mean=m, ci=s[k]["ci95"]))
    return out

def minutes(folder):
    """Calibration run: score on recording 3 against pairs of trials seen beforehand (one pair is about 16.4 s)."""
    s = json.loads((folder / "summary.json").read_text())["models"]; rows = [r for r in csv.DictReader(open(folder / "predictions.csv")) if int(r["trial"]) % 2]; y, who = np.array([int(r["label"]) for r in rows]), np.array([r["person"] for r in rows]); out = {}
    for kind in ("free", "label"):
        for n in (0, 2, 4, 7, 14):
            k = f"motor8:{kind}:{n}"; m = np.mean([v["balanced"] for v in eb.person_scores(y, np.array([int(r[k]) for r in rows]), who, 2).values()]); assert abs(m - s[k]["balanced"]) < 1e-9, k
            out.setdefault(kind, []).append(dict(min=round(n * 16.4 / 60, 2), mean=m, ci=s[k]["ci95"]))
    return out

def positions():
    """Top view of the 64 electrodes: angle kept, distance = angle from the top of the head."""
    pos = {k.lower(): v for k, v in mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"].items()}
    P = np.array([pos[c.lower()] for c in eb.CHANNELS]); P = P - [0, P[:, 1].mean(), 0]; r = np.arccos(np.clip(P[:, 2] / np.linalg.norm(P, axis=1), -1, 1)); a = np.arctan2(P[:, 1], P[:, 0])
    return np.round(np.c_[r * np.cos(a), -r * np.sin(a)] / (np.pi / 2), 3).tolist()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", type=pathlib.Path, default=ROOT / "results"); ap.add_argument("--out", type=pathlib.Path, default=ROOT / "demo/index.html"); ap.add_argument("--rehearsal", action="store_true")
    a = ap.parse_args(); runs, models, trials = {}, [], None
    for run, col, key, name, layout, kind in MODELS:
        if run not in runs: runs[run] = (list(csv.DictReader(open(a.results / run / "predictions.csv"))), json.loads((a.results / run / "summary.json").read_text()))
        rows, summ = runs[run]; summ = summ.get("models", summ); rows = [r for r in rows if int(r["trial"]) % 2 == 1]
        t = [(r["person"], int(r["run"]), int(r["trial"]), int(r["label"])) for r in rows]; assert trials in (None, t); trials = t
        p = [int(r[col]) for r in rows]; assert set(p) <= {0, 1}
        s = eb.person_scores(np.array([x[3] for x in t]), np.array(p), np.array([x[0] for x in t]), 2); m = np.mean([v["balanced"] for v in s.values()])
        assert abs(m - summ[key]["balanced"]) < 1e-9, key                      # the page recomputes from trials; it must match the report
        models.append(dict(id=col, name=name, kind=kind, on=[eb.CHANNELS.index(c) for c in LAYOUTS[layout]], mean=m, ci=summ[key]["ci95"], recall=summ[key]["recall"], pred="".join(map(str, p))))
    people = sorted({x[0] for x in trials}); assert set(people) == set(eb.SPLIT["development"])
    act = np.load(ROOT / "results/demo_activity/change_db.npy"); lab = np.array([x[3] for x in trials]); assert act.shape == (len(trials), 64)   # scripts/activity_maps.py, same trial order
    S = runs[B][1]; pick = lambda k: {q: S[k][q] for q in ("balanced", "ci95", "recall")}
    data = dict(rehearsal=a.rehearsal, people=people, who=[people.index(x[0]) for x in trials], rec=[eb.RUNS.index(x[1]) for x in trials], label="".join(str(x[3]) for x in trials), models=models, steps=sorted(steps(ROOT / "results" / P, P) + steps(ROOT / "results" / E, E), key=lambda m: [x[2] for x in STEPS].index(m["name"])), minutes=minutes(ROOT / "results/calibration_v1"), pos=positions(), act=base64.b64encode(np.clip(np.round(act * 10), -127, 127).astype(np.int8).tobytes()).decode(), avg=[np.round(act[lab == c].mean(0), 3).tolist() for c in (0, 1)],
                primary=S["primary_test"], tasks=dict(rest=pick("rest_all64"), three=pick("three_all64")), config=S["provenance"]["config_sha256"][:12])
    page = (ROOT / "demo/template.html").read_text(); assert page.count("/*DATA*/null") == 1
    a.out.write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))); print(a.out, a.out.stat().st_size // 1024, "KB")

if __name__ == "__main__": main()
