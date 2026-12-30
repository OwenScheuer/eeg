"""The recording server, run for real on a spare port."""
import json, pathlib, signal, socket, subprocess, sys, time, urllib.error, urllib.request
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
@pytest.fixture
def server(tmp_path):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts/record_server.py"), "--port", str(port), "--home", str(tmp_path)], stdout=subprocess.DEVNULL)
    def ask(path, d=None, **head):
        q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if d is None else json.dumps(d).encode(), {"X-Record": "1"} | {k.replace("_", "-"): v for k, v in head.items()})
        try:
            with urllib.request.urlopen(q, timeout=5) as r: return r.status, r.read()
        except urllib.error.HTTPError as e: return e.code, e.read()
    for _ in range(100):
        try: ask("/clock"); break
        except OSError: time.sleep(.1)
    yield ask, p, tmp_path
    p.kill(); p.wait()
def test_a_session_over_the_web_page(server):
    ask, _, home = server; code, b = ask("/start", dict(person="P01", session="short")); assert code == 200; trial = json.loads(b)["blocks"][0]["trials"][0]["id"]; now = json.loads(ask("/clock")[1])["now"]
    assert ask("/event", dict(phase="cue", at=now, trial=trial))[0] == 200; time.sleep(2.5); s = json.loads(ask("/status")[1]); assert s["seconds"] > 1.5 and s["silent"] < 1 and len(s["sensors"]) == 4
    code, b = ask("/finish", dict(complete=False)); r = json.loads(b); assert code == 200 and r["simulated"] and not r["complete"] and r["folder"].startswith(str(home / "simulated"))
def test_wrong_requests_are_refused(server):
    ask, _, home = server; good = dict(person="P01", session="short")
    for path, d, head in (("/start", good, dict(X_Record="0")), ("/start", good, dict(Host="evil.example")), ("/start", good | dict(person="../x"), {}), ("/start", good | dict(session="all"), {}), ("/start", [], {}), ("/event", dict(phase="cue", at=0, trial=0), {}), ("/../README.md", None, {}), ("/session.json", None, {})): assert ask(path, d, **head)[0] in (400, 403, 404), path
    assert not list(home.rglob("*"))
@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGHUP])
def test_closing_the_window_saves_the_session(server, how):
    ask, p, home = server; ask("/start", dict(person="P01", session="short")); time.sleep(1); p.send_signal(how); p.wait(5); f = next(home.rglob("session.json")); i = json.loads(f.read_text()); assert set(i["sha256"]) == {"samples.f32", "blocks.csv", "events.jsonl"} and not i["complete"]
