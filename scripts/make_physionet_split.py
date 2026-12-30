"""Create the locked PhysioNet EEGMMIDB split. Uses participant IDs only; opens no dataset file.

Rule, fixed before the first run (approved by the research lead 2026-12-27, H-03 and H-04):
  excluded       = six people with irregular recordings
  not in holdout = six people whose individual published results Claude had seen
  score          = SHA-256 of "<dataset>:<seed>:<participant id>", seed 20261227 (the date)
  holdout        = the 20 eligible people with the smallest scores; everyone else is development
Refuses to overwrite an existing split.
"""
import hashlib, json, pathlib, sys

DATASET, SEED, N_HOLDOUT = "eegmmidb_v1.0.0", 20261227, 20
IDS = [f"S{i:03d}" for i in range(1, 110)]
EXCLUDED = ["S088", "S089", "S092", "S100", "S104", "S106"]
DEVELOPMENT_ONLY = ["S001", "S002", "S006", "S007", "S017", "S019"]
OUT = pathlib.Path(__file__).resolve().parents[1] / "configs" / "physionet_split.json"

score = lambda p: hashlib.sha256(f"{DATASET}:{SEED}:{p}".encode()).hexdigest()
eligible = sorted((p for p in IDS if p not in EXCLUDED + DEVELOPMENT_ONLY), key=score)
holdout = sorted(eligible[:N_HOLDOUT])
development = [p for p in IDS if p not in EXCLUDED and p not in holdout]
split = {
    "dataset": DATASET, "status": "locked", "created": "2026-12-27", "seed": SEED,
    "method": 'ascending sha256("<dataset>:<seed>:<participant_id>") over eligible people; first 20 are holdout',
    "unit": "participant: every run and trial stays in one partition",
    "generator": "scripts/make_physionet_split.py",
    "excluded_reason": "irregular trial counts, lengths, labels or sampling rate (docs/PHYSIONET_AUDIT.md, 3.3)",
    "development_only_reason": "individual published results were seen before the split",
    "development": development, "holdout": holdout,
    "excluded": EXCLUDED, "development_only": DEVELOPMENT_ONLY,
}
assert (len(development), len(holdout), len(EXCLUDED)) == (83, 20, 6)
assert sorted(development + holdout + EXCLUDED) == IDS and not set(holdout) & set(DEVELOPMENT_ONLY)
if OUT.exists():
    same = json.loads(OUT.read_text()) == split
    print("existing split", "reproduced exactly" if same else "DIFFERS"); sys.exit(not same)
OUT.write_text(json.dumps(split, indent=2) + "\n"); print("holdout:", *holdout)
