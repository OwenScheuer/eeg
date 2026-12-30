"""Download development participants only, verifying every file against PhysioNet's published SHA-256.

Holdout and excluded people are never requested. Resumable: files already verified are skipped.
Files become read-only. Contents are hashed as bytes; no signal or annotation is parsed.
Usage: python3 -I scripts/download_physionet.py [--only S001]
"""
import concurrent.futures as cf, hashlib, json, pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/"
OUT = ROOT / "data" / "eegmmidb_v1.0.0"
split = json.loads((ROOT / "configs/physionet_split.json").read_text())
allowed = set(split["development"])
if "--only" in sys.argv:
    allowed &= {sys.argv[sys.argv.index("--only") + 1]}
assert allowed and not allowed & set(split["holdout"] + split["excluded"])

jobs = []
for line in (ROOT / "configs/eegmmidb_v1.0.0_sha256.txt").read_text().splitlines():
    digest, name = line.split(None, 1)
    m = re.fullmatch(r"(S\d{3})/\1R\d{2}\.edf(\.event)?", name.strip())
    if m and m[1] in allowed:
        jobs.append((digest, name.strip()))
assert len(jobs) == 28 * len(allowed), len(jobs)

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def fetch(job):
    digest, name = job
    dest = OUT / name
    if dest.exists():
        return name, sha(dest) == digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for _ in range(3):
        r = subprocess.run(["curl", "-sSf", "--retry", "3", "--max-time", "180", "-o", str(part), BASE + name])
        if r.returncode == 0 and sha(part) == digest:
            part.chmod(0o444); part.rename(dest)
            return name, True
    return name, False

bad = []
with cf.ThreadPoolExecutor(8) as pool:
    for i, (name, ok) in enumerate(pool.map(fetch, jobs), 1):
        if not ok: bad.append(name)
        if i % 200 == 0: print(f"{i}/{len(jobs)}", flush=True)
print(f"verified {len(jobs) - len(bad)} of {len(jobs)} files for {len(allowed)} people")
for b in bad: print("FAILED", b)
sys.exit(bool(bad))
