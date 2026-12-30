"""Live replay page. Run: .venv/bin/python scripts/live_server.py   then open http://127.0.0.1:8765
Plays a development person's recordings in real time through the live decoder and sends each update to demo/live.html. Reachable from this computer only.
To use a real headset: write a class like live.ReplaySource that yields live.Block, and add it to SOURCES. Nothing else changes; a headset simply has no `truth`."""
import argparse, json, pathlib, sys, threading, time, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import run_live as rl, run_two_stage as ts, stages, live, eeg_baseline as eb, personalize as pz
import numpy as np
from scipy.signal import resample_poly

SHOW = ["C3", "Cz", "C4"]; PAUSED = {}; LAYOUTS = ("two_stage", "motor8", "unicorn")
def replay(person, layout):
    """One (source, truth) pair per recording. truth: [(second, code)], sent to the page only, never to the decoder."""
    names = eb.LAYOUTS["unicorn" if layout == "unicorn" else "motor8"]; keep = [pz.SUB.index(c) for c in names]
    for x, a, _, code in rl.load(person):
        if layout != "unicorn": src = live.ReplaySource(x[keep], names, sizes=8)
        else: src = live.ReplaySource(resample_poly(x[keep], 25, 16, axis=1), names, 250, [10, 14, 7, 21], [(int(s * 250), int(s * 250) + 40) for s in (30, 60, 90, 120)])     # headset-like: 250 Hz, uneven, some samples lost
        yield src, [(s / live.FS, int(c)) for s, c in zip(a, code)]
SOURCES = {"replay": replay}
load_model = lambda layout, k: ts.load_model(k) if layout == "two_stage" else rl.load_model(layout, k)

def session(send, recordings, model, speed, key):
    P = (stages if "decision" in model else live).Pipeline(model)
    for r, (src, truth) in enumerate(recordings):
        P.new_stream(); send("recording", dict(n=r + 1, seconds=src.x.shape[1] / src.fs)); truth = list(truth); clock = time.monotonic(); expect = 0; every = max(1, round(src.fs / 80))
        for b in src:
            t = b.start / src.fs
            while PAUSED.get(key): time.sleep(.05); clock += .05
            wait = clock + (b.start + b.data.shape[1]) / src.fs / speed - time.monotonic()
            if wait > 0: time.sleep(wait)
            elif wait < -.25: clock -= wait                                   # the page or computer fell behind: slow down, never skip
            if b.start != expect: send("lost", dict(t=t))
            expect = b.start + b.data.shape[1]; updates = P.push(b)
            while truth and truth[0][0] <= t: s, c = truth.pop(0); send("truth", dict(t=round(s, 3), code=c))
            k = np.arange(b.start, expect); pick = k % every == 0; rows = [b.names.index(n) for n in SHOW]
            send("signal", dict(t=round(t, 3), v=np.round((b.data[rows] - b.data.mean(0))[:, pick], 1).tolist(), dt=every / src.fs))
            for u in updates: send("update", dict(t=round(u["end"] / live.FS, 3), on=u["on"], shown=u["shown"], m=round(u["m"], 3), h=round(u["h"], 3)))
    send("end", {})

class Page(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def local(self):
        ok = self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")
        if not ok: self.send_error(403)
        return ok
    def reply(self, body, kind): self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
        if not self.local(): return
        if self.headers.get("X-Live") != "1" or q.get("key") not in PAUSED: return self.send_error(400)
        PAUSED[q["key"]] = q.get("paused") == "1"; self.reply(b"{}", "application/json")
    def do_GET(self):
        if not self.local(): return
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/": return self.reply((eb.ROOT / "demo/live.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/people": return self.reply(json.dumps(INFO).encode(), "application/json")
        if u.path != "/stream": return self.send_error(404)
        person, layout, key = q.get("person"), q.get("layout", "two_stage"), q.get("key", "")
        if person not in FOLD or layout not in LAYOUTS or not key.isalnum() or len(key) > 40: return self.send_error(400)
        speed = {"1": 1, "2": 2, "4": 4}.get(q.get("speed"), 1); self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers(); PAUSED[key] = False
        def send(kind, d): self.wfile.write(f"event: {kind}\ndata: {json.dumps(d)}\n\n".encode()); self.wfile.flush()
        try: session(send, SOURCES["replay"](person, layout), load_model(layout, FOLD[person]), speed, key)
        except (BrokenPipeError, ConnectionResetError): pass
        finally: PAUSED.pop(key, None); self.close_connection = True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--open", action="store_true"); a = ap.parse_args()
    if not all((d / "summary.json").exists() for d in (rl.OUT, ts.OUT)): sys.exit("Run scripts/run_live.py and scripts/run_two_stage.py first: the page needs their models.")
    read = lambda d, n: json.loads((d / n).read_text()); FOLD = {p: k for k, f in enumerate(read(rl.CFG.parent, rl.CFG.name)["folds"]) for p in f}; KEYS = ("correct", "wrong", "false_per_minute")
    T, per = read(rl.OUT, "summary.json")["tables"], read(rl.OUT, "per_person.json"); T["two_stage"], per["two_stage"] = read(ts.OUT, "summary.json")["tables"]["motor8|two_stage"], read(ts.OUT, "per_person.json")["motor8|two_stage"]
    RATES = read(rl.OUT, "rates.json"); RESULT = dict(two_stage="two_stage", motor8="motor8", unicorn="unicorn_headset"); lead = {p: v["lead"] for p, v in per["two_stage"].items()}; mid = np.median(list(lead.values()))
    INFO = dict(typical=min(lead, key=lambda p: (abs(lead[p] - mid), p)), people={p: {l: {k: float(np.mean(per[n][p][k])) for k in KEYS} for l, n in RESULT.items()} for p in sorted(lead)}, average={l: {k: T[n][k]["mean"] for k in KEYS} | RATES.get(n, {}) for l, n in RESULT.items()},
        thresholds={p: {l: load_model(l, k)["settings"] for l in LAYOUTS} for p, k in FOLD.items()}); INFO["average"]["two_stage"]["side_unclear"] = T["two_stage"]["outcomes"]["side_unclear"]["mean"]
    ThreadingHTTPServer.request_queue_size = 32; server = ThreadingHTTPServer(("127.0.0.1", a.port), Page); server.daemon_threads = True; url = f"http://127.0.0.1:{a.port}"; print("Live page:", url, "(Ctrl+C to stop)", flush=True)
    if a.open: threading.Timer(.5, webbrowser.open, [url]).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
