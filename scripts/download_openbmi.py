"""Download OpenBMI (Lee2019) motor-imagery and artifact files for development participants only.

Holdout people are never requested. Two sources of the same original .mat files:
  motor imagery  NEMAR nm000338 "sourcedata" mirror; every file must match the SHA-256 NEMAR publishes (configs/openbmi_published_sha256.txt)
  artifacts      GigaDB 100542 (NEMAR does not hold them). GigaDB publishes no checksums, so byte count and the server's MD5 ETag are used
Our own SHA-256 of everything that arrived goes to configs/openbmi_sha256.txt.
Gentle on purpose: two files at a time, stops if under 22 GB of disk would remain. Resumable. Files become read-only.
Files are hashed as bytes; nothing is parsed.   Usage: python3 -I scripts/download_openbmi.py [--only L01] [--skip L01]
"""
import concurrent.futures as cf, hashlib, json, pathlib, shutil, subprocess, sys, threading

ROOT = pathlib.Path(__file__).resolve().parents[1]
GIGADB = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/"
NEMAR = "https://nemar.s3.us-east-2.amazonaws.com/nm000338/objects/SHA256E-s{size}--{sha}.mat"
OUT, SUMS, KEEP_FREE = ROOT / "data" / "openbmi_lee2019", ROOT / "configs" / "openbmi_sha256.txt", 22e9
split = json.loads((ROOT / "configs/openbmi_split.json").read_text()); people = list(split["development"])
option = lambda f: [sys.argv[sys.argv.index(f) + 1]] if f in sys.argv else []
if option("--only"): people = [p for p in people if p in option("--only")]
people = [p for p in people if p not in option("--skip")]
assert people and not set(people) & set(split["holdout"])
published = {n: (h, int(s)) for h, s, n in (l.split() for l in (ROOT / "configs/openbmi_published_sha256.txt").read_text().splitlines())}
known = {n: h for h, n in (l.split() for l in SUMS.read_text().splitlines())} if SUMS.exists() else {}
lock = threading.Lock()

def digest(path, kind):
    h = hashlib.new(kind)
    with path.open("rb") as f:
        while b := f.read(2 ** 22): h.update(b)
    return h.hexdigest()

def fetch(job):
    p, s, kind = job; assert p in split["development"] and p not in split["holdout"]
    i = int(p[1:]); name = f"session{s}/s{i}/sess{s:02d}_subj{i:02d}_EEG_{kind}.mat"; dest = OUT / name; md5 = None
    if dest.exists() and name in known: return name, True, "already here"
    if kind == "MI": sha, size = published[name]; url = NEMAR.format(size=size, sha=sha)
    else:
        url = GIGADB + name; head = subprocess.run(["curl", "-sSfI", "--retry", "5", "--max-time", "60", url], capture_output=True, text=True).stdout
        h = {l.split(":", 1)[0].lower(): l.split(":", 1)[1].strip() for l in head.splitlines() if ":" in l}
        if "content-length" not in h: return name, False, "no answer from server"
        size, md5, sha = int(h["content-length"]), h["etag"].strip('"'), None
        if "-" in md5: return name, False, "no usable checksum"
    if shutil.disk_usage(ROOT).free - size < KEEP_FREE: return name, False, "stopped to keep disk space free"
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_name(dest.name + ".part")
    for _ in range(6):
        subprocess.run(["curl", "-sSf", "--retry", "5", "--retry-all-errors", "--speed-limit", "20000", "--speed-time", "60", "-C", "-", "-o", str(part), url])
        if part.exists() and part.stat().st_size >= size:
            got = digest(part, "sha256")
            if got != sha if sha else digest(part, "md5") != md5: part.unlink(); continue
            part.chmod(0o444); part.rename(dest)
            with lock, SUMS.open("a") as f: f.write(f"{got}  {name}\n")
            return name, True, "published SHA-256 matches" if sha else "server MD5 matches"
    return name, False, "download failed"

if __name__ == "__main__":
    jobs = [(p, s, k) for p in people for s in (1, 2) for k in ("Artifact", "MI")]; bad, notes = [], {}
    with cf.ThreadPoolExecutor(2) as pool:
        for i, (name, ok, note) in enumerate(pool.map(fetch, jobs), 1):
            notes[note] = notes.get(note, 0) + 1; bad += [] if ok else [name]
            if not ok or i % 16 == 0: print(f"{i}/{len(jobs)} {name}: {note}", flush=True)
    print(f"complete: {len(jobs) - len(bad)} of {len(jobs)} files for {len(people)} people, {len(bad)} failed; {notes}")
    sys.exit(bool(bad))
