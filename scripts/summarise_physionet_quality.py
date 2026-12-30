"""Summarise results/quality_audit. Label-blind for signals. Flags are descriptive: nothing is excluded.
Suspect channel-run = 8-30 Hz amplitude above 3x or below 1/3 of that run's median channel."""
import collections as C, csv, json, pathlib
import numpy as np
D = pathlib.Path(__file__).resolve().parents[1] / "results/quality_audit"
R = list(csv.DictReader(open(D / "runs.csv"))); A = json.load(open(D / "annotations.json")); Z = np.load(D / "channels.npz")
P, N, ch, B = Z["person"], Z["run"], Z["channel"], Z["bands"]; mb = B[..., 1]; med = np.median(mb, 1, keepdims=True)
bad = (mb > 3 * med) | (mb < med / 3); im = np.isin(N, [4, 8, 12]); people = sorted(set(P)); S = {}
task = [r for r in R if int(r["run"]) > 2]
S["runs"], S["task_runs"], S["people"] = len(R), len(task), len(people)
S["tail_runs"] = sum(float(r["constant_tail_s"]) > .05 for r in R); S["tail_max_s"] = max(float(r["constant_tail_s"]) for r in R)
S["tail_overlaps_labelled_trial"] = sum(float(r["constant_tail_s"]) > float(r["unlabelled_end"]) + .02 for r in task)
S["identical_channel_pairs"] = sum(int(r["identical_channel_pairs"]) for r in R)
seq = {k: [c for *_, c in v if c != "T0"] for k, v in A.items() if int(k[-2:]) > 2}
S["runs_where_even_trial_opposite_previous"] = sum(all(s[i] != s[i-1] for i in range(1, 15, 2)) for s in seq.values())
odd = [s[i] != s[i-1] for s in seq.values() for i in range(2, 15, 2)]; S["odd_trial_opposite_previous"] = round(float(np.mean(odd)), 3)
S["accuracy_of_guessing_opposite_of_previous"] = round(float(np.mean([s[i] != s[i-1] for s in seq.values() for i in range(1, 15)])), 3)
S["suspect_channel_runs"], S["channel_runs"] = int(bad.sum()), int(bad.size); S["runs_with_4plus_suspect"] = int((bad.sum(1) >= 4).sum())
S["suspect_by_channel"] = C.Counter(str(c) for i in range(len(bad)) for c in ch[bad[i]]).most_common(12)
S["persistent_suspects"] = {str(q): [str(c) for c in ch[bad[P == q].mean(0) >= .5]] for q in people if (bad[P == q].mean(0) >= .5).any()}
mot = ["C3", "Cz", "C4", "Fc3", "Fc4", "Cp3", "Cpz", "Cp4", "Fz", "Pz", "Po7", "Oz", "Po8"]; ix = [list(ch).index(c) for c in mot]
S["suspect_in_249_imagery_runs"] = {c: int(bad[im][:, i].sum()) for c, i in zip(mot, ix)}
S["people_with_motor_suspect_in_imagery"] = sorted({str(q) for q in people for i in ix[:8] if bad[im & (P == q)][:, i].any()})
pm = {str(q): round(float(np.median(mb[P == q])), 1) for q in people}; S["amp_8_30_uV_pct_5_50_95"] = np.percentile(list(pm.values()), [5, 50, 95]).round(1).tolist()
S["amp_low"], S["amp_high"] = sorted(pm.items(), key=lambda z: z[1])[:5], sorted(pm.items(), key=lambda z: -z[1])[:5]
l = {str(q): round(float(np.median(B[P == q][..., 3] / B[P == q][..., 1])), 2) for q in people}; S["line_noise_exceeds_8_30"] = {k: v for k, v in sorted(l.items(), key=lambda z: -z[1]) if v > 1}
m = {str(q): round(float(np.median((B[..., 2] / B[..., 1])[P == q])), 2) for q in people}; S["high_frequency_ratio_top"] = sorted(m.items(), key=lambda z: -z[1])[:8]; S["high_frequency_ratio_median"] = round(float(np.median(list(m.values()))), 2)
S["near_identical_pairs_by_person"] = C.Counter({q: sum(int(r["n_corr_999"]) for r in R if r["person"] == q) for q in people}).most_common(8)
S["runs_with_near_identical_pair"] = sum(int(r["n_corr_999"]) > 0 for r in R)
json.dump(S, open(D / "summary.json", "w"), indent=1); print(json.dumps(S))
