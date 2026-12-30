"""Download Shin2022 (NEMAR nm000315) original BCI2000 recordings for development participants only.

Holdout people are never requested: neither their files nor their file pointers. The figshare original is one zip with everybody in it, so it is not used.
Every file must match the SHA-256 in NEMAR's public file pointers, saved in configs/shin_published_sha256.txt.
Stops if under 22 GB of disk would remain. Resumable. Files become read-only and are hashed as bytes; nothing is parsed.
Usage: python3 -I scripts/download_shin.py list | get
"""
import concurrent.futures as cf, hashlib, json, pathlib, re, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT, SUMS = ROOT / "data/shin2022", ROOT / "configs/shin_published_sha256.txt"
split = json.loads((ROOT / "configs/shin_split.json").read_text()); dev = {int(p[1:]) for p in split["development"]}; assert not dev & {int(p[1:]) for p in split["holdout"]}
RAW, TREE = "https://raw.githubusercontent.com/nemarDatasets/nm000315/main/", "https://api.github.com/repos/nemarDatasets/nm000315/git/trees/HEAD?recursive=1"
def curl(url, *a): return subprocess.run(["curl", "-sSfL", "--retry", "5", "--max-time", "300", *a, url], capture_output=True, check=True).stdout
def person(path): return int(re.match(r"S(\d\d)_", path)[1])
def pointer(path):
    assert person(path) in dev; m = re.search(rb"SHA256E-s(\d+)--([0-9a-f]{64})", curl(RAW + "sourcedata/" + path)); return f"{m[2].decode()}  {m[1].decode()}  {path}"
def get(line):
    sha, size, path = line.split(); assert person(path) in dev; dest = OUT / path; ok = lambda f: hashlib.sha256(f.read_bytes()).hexdigest() == sha
    if dest.exists(): return path, ok(dest)
    if shutil.disk_usage(ROOT).free - int(size) < 22e9: return path, False
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_name(dest.name + ".part"); curl(f"https://nemar.s3.us-east-2.amazonaws.com/nm000315/objects/SHA256E-s{size}--{sha}.dat", "-o", str(part))
    if not ok(part): part.unlink(); return path, False
    part.chmod(0o444); part.rename(dest); return path, True
if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as pool:
        if sys.argv[1] == "list":
            names = [x["path"][11:] for x in json.loads(curl(TREE))["tree"] if re.match(r"sourcedata/S\d\d_\d+/.*\.dat$", x["path"])]; lines = list(pool.map(pointer, sorted(n for n in names if person(n) in dev)))
            assert len(lines) == 88; SUMS.write_text("\n".join(lines) + "\n"); print(len(lines), "files", sum(int(l.split()[1]) for l in lines) / 1e6, "MB")
        else:
            r = list(pool.map(get, SUMS.read_text().splitlines())); bad = [p for p, ok in r if not ok]; print(f"{len(r) - len(bad)} of {len(r)} files match their published SHA-256; failed: {bad}"); sys.exit(bool(bad))
