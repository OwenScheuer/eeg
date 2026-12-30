"""Makes the spoken cues and the soft tone once (demo/cues). macOS voice; silence trimmed so each file starts with the word, and both words equally loud."""
import pathlib, subprocess, tempfile, wave
import numpy as np
OUT = pathlib.Path(__file__).resolve().parents[1] / "demo/cues"; FS = 44100
def write(name, x):
    with wave.open(str(OUT / f"{name}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS); w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for word in ("left", "right"):
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["say", "-o", f"{t}/a.aiff", word], check=True); subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{FS}", "-c", "1", f"{t}/a.aiff", f"{t}/a.wav"], check=True)
            with wave.open(f"{t}/a.wav") as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768
        k = np.flatnonzero(np.abs(x) > .02 * np.abs(x).max()); x = x[k[0]:k[-1]]; n = FS // 500; x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n); x = x / np.sqrt(np.mean(x ** 2)) * .12; write(word, x); print(word, round(len(x) / FS, 3), "s, peak", round(float(np.abs(x).max()), 2))
    t = np.arange(int(.18 * FS)) / FS; write("tone", .16 * np.sin(2 * np.pi * 523 * t) * np.exp(-t * 18) * np.minimum(1, t * 400))
