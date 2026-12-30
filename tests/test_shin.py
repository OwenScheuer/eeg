"""Loader and split of Shin2022. The file used here is made up."""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / "scripts")]
import numpy as np, pytest
import shin as sh

def test_holdout_is_refused_before_any_file_is_named():
    assert len(sh.SPLIT["development"]) == 8 and len(sh.SPLIT["holdout"]) == 2 and not set(sh.SPLIT["development"]) & set(sh.SPLIT["holdout"])
    for p in sh.SPLIT["holdout"] + ["S001", "L01", "D11"]:
        with pytest.raises(PermissionError): sh.path(p, "BW30")
def test_download_list_has_development_people_only():
    l = (sh.ROOT / "configs/shin_published_sha256.txt").read_text().splitlines(); assert len(l) == 88 and {f"D{x.split()[2][1:3]}" for x in l} == set(sh.SPLIT["development"])
@pytest.fixture
def fake(tmp_path, monkeypatch):
    n = 2000; x = np.random.default_rng(0).normal(size=(16, n)).astype("<f4"); t, f, q, c = (np.zeros(n, int) for _ in range(4))
    for a, k, r in ((500, 1, 1), (1200, 2, 0)): t[a:a + 480] = k; f[a + 100:a + 400] = 1; q[a + 400:a + 480] = r; c[a:a + 480] = 3000 + k
    v = np.zeros((n, 5), np.uint8); v[:, 0] = t; v[:, 1] = f << 6 | q; v[:, 2] = (c & 15) << 4; v[:, 3] = c >> 4      # CursorPosX: 12 bits starting at bit 4 of byte 2
    text = "\r\n".join(["BCI2000V= 1.1 HeaderLen= 00000 SourceCh= 16 StatevectorLen= 5 DataFormat= float32", "[ State Vector Definition ] ", "TargetCode 8 0 0 0", "ResultCode 2 0 1 0", "Feedback 1 0 1 6", "CursorPosX 12 0 2 4", "[ Parameter Definition ] ", "A:B matrix Targets= 2 { pos%20x pos%20y pos%20z width%20x width%20y width%20z } 96 50 50 8 50 8 4 50 50 8 50 8 // x", "", ""]); text = text.replace("00000", f"{len(text):05d}")
    p = tmp_path / "a.dat"; p.write_bytes(text.encode() + b"".join(x[:, i].tobytes() + v[i].tobytes() for i in range(n))); monkeypatch.setattr(sh, "path", lambda *a: p); return x, c
def test_samples_states_and_trials_are_read_exactly(fake):
    x, c = fake; r = sh.load("D01", "BW30"); assert np.array_equal(r["x"], x) and np.array_equal(r["states"]["CursorPosX"], c) and r["extra_bytes"] == 0; T = sh.trials(r)
    assert [(t["y"], t["shown"], t["start"], t["stop"], t["end"], t["result"]) for t in T] == [(1, 500, 600, 900, 980, 1), (0, 1200, 1300, 1600, 1680, 0)]
