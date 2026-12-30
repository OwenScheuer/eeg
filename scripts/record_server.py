"""Recording page. Run: .venv/bin/python scripts/record_server.py --open   Reachable from this computer only.
To use a real headset: write a source like recorder.SimulatedHeadset and add it to SOURCES. Nothing else changes."""
import argparse, json, pathlib, signal, sys, threading, time, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import recorder as rc

SOURCES = {"simulated": rc.SimulatedHeadset}; NOW = {}; LOCK = threading.Lock(); SETTINGS = dict(source="simulated", fast=1., home=rc.HOME)
CUES = {f"/{n}.wav" for n in ("left", "right", "tone")}
class Page(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def local(self):
        ok = self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost"); ok or self.send_error(403); return ok
    def reply(self, d, kind="application/json"): b = d if isinstance(d, bytes) else json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if not self.local(): return
        path = urllib.parse.urlparse(self.path).path; r = NOW.get("recorder")
        if path == "/": return self.reply((rc.ROOT / "demo/record.html").read_bytes(), "text/html; charset=utf-8")
        if path in CUES: return self.reply((rc.ROOT / "demo/cues" / path[1:]).read_bytes(), "audio/wav")
        if path == "/clock": return self.reply(dict(now=time.monotonic()))
        if path == "/status": return self.reply(r.status() if r else dict(idle=True, simulated=SETTINGS["source"] == "simulated"))
        self.send_error(404)
    def do_POST(self):
        if not self.local(): return
        n = self.headers.get("Content-Length") or "0"
        if self.headers.get("X-Record") != "1" or not n.isdecimal() or int(n) >= 5000: return self.send_error(400)      # a web page elsewhere can't send this header
        try:
            q = json.loads(self.rfile.read(int(n)) or b"{}"); r = NOW.get("recorder")
            with LOCK:
                if self.path == "/start":
                    if q["session"] not in ("full", "short", "check"): raise ValueError("unknown session")
                    if r: r.finish(False)                                       # a page that was closed or reloaded; what it recorded stays, marked unfinished
                    r = NOW["recorder"] = rc.Recorder(SOURCES[SETTINGS["source"]](), q["person"], q["session"], home=SETTINGS["home"], fast=SETTINGS["fast"]).start(); return self.reply(dict(blocks=r.plan))
                if not r: raise ValueError("no session is running")
                if self.path == "/event": r.event(q["phase"], q["at"], q.get("trial"), q.get("value"), q.get("rtt")); return self.reply({})
                if self.path == "/finish": NOW.pop("recorder"); return self.reply(rc.report(r.finish(bool(q.get("complete")))))
            self.send_error(404)
        except (ValueError, KeyError, TypeError) as e: self.send_response(400); self.end_headers(); self.wfile.write(str(e).encode())
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8766); ap.add_argument("--open", action="store_true"); ap.add_argument("--fast", type=float, default=1., help="divide every time by this, for testing only"); ap.add_argument("--home", type=pathlib.Path, default=rc.HOME); a = ap.parse_args(); SETTINGS |= dict(fast=a.fast, home=a.home)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Page); server.daemon_threads = True; url = f"http://127.0.0.1:{a.port}"; print("Recording page:", url, "(Ctrl+C to stop)", flush=True)
    if a.open: threading.Timer(.5, webbrowser.open, [url]).start()
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, lambda *_: sys.exit())      # closing the Terminal window also closes the files properly
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: r = NOW.get("recorder"); r and r.finish(False)
