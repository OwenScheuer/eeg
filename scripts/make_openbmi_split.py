"""Create the locked OpenBMI (Lee2019, motor imagery) split. Uses participant IDs only; opens no dataset file.

Rule, set by the research lead 2026-12-28: 43 development, 11 holdout people.
Made before Claude opened the paper, whose tables list individual accuracies.
  score   = SHA-256 of "<dataset>:<seed>:<participant id>", seed 20261228 (the date), the same method as the PhysioNet split
  holdout = the 11 people with the smallest scores. Both sessions of a person stay together.
Refuses to overwrite an existing split.
"""
import hashlib, json, pathlib, sys

DATASET, SEED, N_HOLDOUT = "openbmi_lee2019_mi", 20261228, 11
IDS = [f"L{i:02d}" for i in range(1, 55)]     # L01 is the dataset's subject 1; the L keeps these apart from PhysioNet's S numbers
OUT = pathlib.Path(__file__).resolve().parents[1] / "configs" / "openbmi_split.json"

score = lambda p: hashlib.sha256(f"{DATASET}:{SEED}:{p}".encode()).hexdigest()
holdout = sorted(sorted(IDS, key=score)[:N_HOLDOUT]); development = [p for p in IDS if p not in holdout]
split = {"dataset": DATASET, "status": "locked", "created": "2026-12-28", "seed": SEED,
         "method": 'ascending sha256("<dataset>:<seed>:<participant_id>") over all 54 people; first 11 are holdout',
         "unit": "participant: both sessions, every phase and trial stay in one partition", "generator": "scripts/make_openbmi_split.py",
         "development": development, "holdout": holdout}
assert (len(development), len(holdout)) == (43, 11) and sorted(development + holdout) == IDS
if OUT.exists():
    same = json.loads(OUT.read_text()) == split; print("existing split", "reproduced exactly" if same else "DIFFERS"); sys.exit(not same)
OUT.write_text(json.dumps(split, indent=2) + "\n"); OUT.chmod(0o444); print("holdout:", *holdout)
