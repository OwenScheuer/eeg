"""Guarded loader for OpenBMI (Lee2019) motor imagery. Development people only (configs/openbmi_split.json)."""
import json, pathlib
import numpy as np
from scipy.io import loadmat

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, SPLIT = ROOT / "data/openbmi_lee2019", json.loads((ROOT / "configs/openbmi_split.json").read_text())
FS, SESSIONS = 1000, (1, 2)
CHANNELS = ("Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 FC3 FC4 C5 C1 C2 C6 CP3 CPz CP4 "
            "P1 P2 POz FT9 FTT9h TTP7h TP7 TPP9h FT10 FTT10h TPP8h TP8 TPP10h F9 F10 AF7 AF3 AF4 AF8 PO3 PO4").split()

def path(person, session, kind):
    """Refuses anyone outside the development list before a file name even exists."""
    if person not in SPLIT["development"] or person in SPLIT["holdout"]: raise PermissionError(f"{person} is not an OpenBMI development participant")
    assert session in SESSIONS and kind in ("MI", "Artifact"); i = int(person[1:])
    return DATA / f"session{session}/s{i}/sess{session:02d}_subj{i:02d}_EEG_{kind}.mat"

def load(person, session, phase="train"):
    """One recording as plain arrays: x (electrodes, samples) in microvolts, cue samples (used as array positions: the file's own cut trials start exactly there), labels 0=left 1=right, emg, pre/post rest.
    phase 'train' is the offline phase with no feedback; 'test' is the online phase, where the cross on screen moves; 'artifact' is the deliberate-artifact file."""
    key = "EEG_Artifact" if phase == "artifact" else f"EEG_MI_{phase}"
    r = loadmat(path(person, session, "Artifact" if phase == "artifact" else "MI"), variable_names=[key])[key][0, 0]
    names = [str(np.squeeze(c)) for c in r["chan"].ravel()]
    out = dict(x=r["x"].T, cues=r["t"].ravel().astype(int), fs=int(r["fs"].item()), names=names, emg=r["EMG"].T, classes=[str(np.squeeze(c)) for c in r["y_class"].ravel()], codes=r["y_dec"].ravel().astype(int), smt=r["smt"])
    if phase != "artifact": out |= dict(y=np.array([{"left": 0, "right": 1}[c] for c in out["classes"]]), pre=r["pre_rest"].T, post=r["post_rest"].T)
    return out
