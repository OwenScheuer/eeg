"""Create the locked Shin2022 (NEMAR nm000315) split. Uses participant numbers only; opens no dataset file.

Made 2026-12-29 before Claude read the README, any paper, or any signal, at the research lead's request for a split first.
The 8:2 ratio follows the roughly 80:20 of the earlier splits. Claude chose it; it awaits the research lead's review.
  score   = SHA-256 of "<dataset>:<seed>:<participant id>", seed 20261229 (the date), the same method as the earlier splits
  holdout = the 2 people with the smallest scores. All runs of a person stay together.
Refuses to overwrite an existing split.
"""
import hashlib, json, pathlib, sys

DATASET, SEED, N_HOLDOUT = "shin2022_nm000315", 20261229, 2
IDS = [f"D{i:02d}" for i in range(1, 11)]     # D01 is sub-1; the D (dry) keeps these apart from S (PhysioNet) and L (OpenBMI)
OUT = pathlib.Path(__file__).resolve().parents[1] / "configs" / "shin_split.json"

score = lambda p: hashlib.sha256(f"{DATASET}:{SEED}:{p}".encode()).hexdigest()
holdout = sorted(sorted(IDS, key=score)[:N_HOLDOUT]); development = [p for p in IDS if p not in holdout]
split = {"dataset": DATASET, "status": "locked", "created": "2026-12-29", "seed": SEED,
         "method": 'ascending sha256("<dataset>:<seed>:<participant_id>") over all 10 people; first 2 are holdout',
         "unit": "participant: every run stays in one partition", "generator": "scripts/make_shin_split.py",
         "development": development, "holdout": holdout}
assert (len(development), len(holdout)) == (8, 2) and sorted(development + holdout) == IDS
if OUT.exists():
    same = json.loads(OUT.read_text()) == split; print("existing split", "reproduced exactly" if same else "DIFFERS"); sys.exit(not same)
OUT.write_text(json.dumps(split, indent=2) + "\n"); OUT.chmod(0o444); print("holdout:", *holdout)
