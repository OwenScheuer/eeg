"""Like-for-like comparison added after the live run: every activation per minute, during imagining and during rest, from the saved updates.
summary.json's trial_per_minute counts only the first activation in each trial, so it must not be compared with false_per_minute. Writes results/live_v1/rates.json."""
import csv, json
import numpy as np
import eye_check as ec, live, run_live as rl

def rates(name):
    Z = np.load(rl.OUT / f"updates_{name}.npz"); count = {}
    for r in csv.DictReader(open(rl.OUT / "periods.csv")):
        on = Z[f"{r['person']}_{r['run']}_on"].astype(int); ends = live.WIN + live.HOP * np.arange(len(on)); a, b = int(r["start"]), int(r["end"]); new = (on != 0) & (np.append(0, on[:-1]) != on)
        n = int((new & (ends >= a) & (ends < b)).sum()); c = count.setdefault(r["person"], np.zeros((2, 4))); c[int(int(r["code"]) > 0)] += [n, (b - a) / live.FS / 60, n > 0, 1]
    c = np.stack(list(count.values())); per = c[:, :, 0] / c[:, :, 1]; share = c[:, :, 2] / c[:, :, 3]
    return dict(rest_per_minute=float(per[:, 0].mean()), imagining_per_minute=float(per[:, 1].mean()), per_minute_difference=ec.paired(per[:, 1], per[:, 0]), rests_with_activation=float(share[:, 0].mean()), trials_with_activation=float(share[:, 1].mean()), share_difference=ec.paired(share[:, 1], share[:, 0]))
if __name__ == "__main__":
    out = {n: rates(n) for n in ("motor8", "motor8_eyeclean", "unicorn", "unicorn_headset", "unicorn_eyeclean")}; (rl.OUT / "rates.json").write_text(json.dumps(out, indent=1)); S = json.loads((rl.OUT / "summary.json").read_text())
    for n, r in out.items(): assert abs(r["rest_per_minute"] - S["tables"][n]["false_per_minute"]["mean"]) < 1e-9; print(n, json.dumps(r))
