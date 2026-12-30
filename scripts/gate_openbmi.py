"""Apply the audit rules of docs/OPENBMI_PLAN.md to results/openbmi_audit/recordings.json. Reads no signals."""
import collections, hashlib, json, sys
import numpy as np
import openbmi as ob
OUT = ob.ROOT / "results/openbmi_audit"; R = json.loads((OUT / "recordings.json").read_text()); off = [r["offline"] for r in R]; on = [r["online"] for r in R]; MOVE = "FC3 FC4 C3 Cz C4 CP3 CPz CP4".split()
published = {n: h for h, _, n in (l.split() for l in (ob.ROOT / "configs/openbmi_published_sha256.txt").read_text().splitlines())}; ours = {n: h for h, n in (l.split() for l in (ob.ROOT / "configs/openbmi_sha256.txt").read_text().splitlines())}
seqs = [o["sequence"] for o in off]; M = np.array([[c == "R" for c in s] for s in seqs if len(s) == 100])
def opposite(S): d = S[:, 1:] != S[:, :-1]; return dict(all=float(d.mean()), even_trials=float(d[:, ::2].mean()), odd_trials=float(d[:, 1::2].mean()), by_person_min=float(d.mean(1).min()), by_person_max=float(d.mean(1).max()))
def next_guess(S, k=4):
    """Best guess of each trial from the k before it, learned on other recordings: catches any repeating rule."""
    hit = []
    for i in range(len(S)):
        T = collections.defaultdict(lambda: [0, 0])
        for j in range(len(S)):
            if j != i:
                for t in range(k, 100): T[tuple(S[j, t - k:t])][int(S[j, t])] += 1
        hit += [int(np.argmax(T[tuple(S[i, t - k:t])]) == S[i, t]) for t in range(k, 100)]
    return float(np.mean(hit))
order = opposite(M); same = [(R[i]["person"], R[i]["session"], R[j]["person"], R[j]["session"]) for i in range(len(R)) for j in range(i) if seqs[i] == seqs[j]]; agree = [float((M[i] == M[j]).mean()) for i in range(len(M)) for j in range(i)]
flags = collections.Counter(c for o in off for c in o["flagged"]); bad = sum(c in o["flagged"] or c in o["flat_channels"] for o in off for c in MOVE) / (8 * len(off)); dig = collections.Counter(r["digest"] for r in R)
gates = {"1 files and layout": len(R) == 86 and all(ours[n] == h for n, h in published.items()) and all(o["rate"] == 1000 and o["channels_ok"] for o in off) and all(o["finite"] for o in off),
         "2 labels and timing": all(o["trials"] == 100 and 45 <= o["left"] <= 55 and o["codes_ok"] and o["epochs_start_at_cue"] for o in off), "3 order gives nothing away": all(.45 <= order[k] <= .55 for k in ("all", "even_trials", "odd_trials")) and next_guess(M) <= .55,
         "4 no duplicates": max(dig.values()) == 1, "5 movement electrodes": bad < .05}
q = lambda k, src=off: [float(v) for v in np.percentile([o[k] for o in src], [0, 50, 100])]
person_tag = [f"{r['person']}/{r['session']}" for r in R]
eye = {f"{b}:{k}": [float(np.median([r["artifact"][f"{b}:{k}"][w] for r in R if f"{b}:{k}" in r["artifact"]])) for w in ("eye", "move")] for b in ("slow", "band") for k in ("eyemovement_blinking", "eyemovement_horizen", "eyemovement_vertical", "teeth", "EMG_bothHandGrasping")}
out = dict(gates=gates, passed=all(gates.values()), order=order | dict(next_from_last_4=next_guess(M), identical_sequences=same, agreement_between_recordings=[min(agree), float(np.mean(agree)), max(agree)]), movement_flagged_share=bad, flagged_electrodes=flags.most_common(12), flagged_per_recording={t: o["flagged"] for t, o in zip(person_tag, off) if o["flagged"]},
    timing=dict(offline_gap=q("gap_median"), offline_gap_min=q("gap_min"), offline_gap_max=q("gap_max"), online_gap=q("gap_median", on), minutes=[v / 60 for v in q("seconds")]), online=dict(trials=sorted({o["trials"] for o in on}), balanced=all(o["left"] == o["right"] for o in on)),
    signal={k: q(k) for k in ("band_uV", "line_over_band_move", "muscle_30_58_over_band", "high_edge_hz", "repeat_fraction_max", "trials_over_100uV")}, big_trials={t: o["trials_over_100uV"] for t, o in zip(person_tag, off) if o["trials_over_100uV"] > 5}, near_identical={t: o["near_identical"][:6] for t, o in zip(person_tag, off) if o["near_identical"]}, flat={t: o["flat_channels"] for t, o in zip(person_tag, off) if o["flat_channels"]},
    muscle_change_median=np.median([o["emg_log_change_cue_vs_before"] for o in off], 0).tolist(), muscle_change_over_half={t: o["emg_log_change_cue_vs_before"] for t, o in zip(person_tag, off) if max(o["emg_log_change_cue_vs_before"]) > .5}, deliberate_artifacts_uV_eye_then_movement=eye, artifact_classes=collections.Counter(tuple(r["artifact"]["classes"]) for r in R).most_common(3).__repr__())
json.dump(out, open(OUT / "summary.json", "w"), indent=1); print(json.dumps(out, indent=1)[:9000]); sys.exit(not out["passed"])
