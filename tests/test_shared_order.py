"""scripts/check_shared_order.py on made-up orders: it must see a shared order, and must not invent one."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import check_shared_order as c

def orders(n, seed=0):
    r = np.random.default_rng(seed); return ["".join(r.permutation(list("LR" * 50))) for _ in range(n)]

def test_a_shared_order_gives_the_answer_away():
    o = orders(1)[0]; assert np.mean(c.majority([(p, 0, o) for p in range(20)])) == 1

def test_random_orders_do_not():
    assert abs(np.mean(c.majority([(p, 0, o) for p, o in enumerate(orders(60))])) - .5) < .04

def test_a_persons_own_recordings_are_never_used():
    a, b = orders(2); flip = "".join("LR"[x == "L"] for x in a)
    assert np.mean(c.majority([("p", 0, a), ("p", 0, a), ("q", 0, flip)])[0]) == 0

def test_removing_the_same_order_removes_the_leak():
    a, b = orders(2); s = c.majority([(p, 0, a) for p in range(9)] + [("x", 0, b)], need_other_order=True); assert np.mean(s[0]) < .7

def test_drift_sees_a_trend():
    assert c.drift(["L" * 50 + "R" * 50]) == 1 and c.drift(["LR" * 50]) < .53
