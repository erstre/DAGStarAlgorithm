import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import itertools, time
from instances import load_riot_py, load_ysb_py
from ilp import solve

def brute(I, mig_prev=None):
    free = [v for v in I.ops if len(I.configs[v]) > 1]
    best = (float('inf'), None)
    base = {v: 0 for v in I.ops}
    for combo in itertools.product(*[range(len(I.configs[v])) for v in free]):
        a = dict(base); a.update(zip(free, combo))
        c = I.evaluate(a, mig_prev)
        if c < best[0]: best = (c, a)
    return best

cases = [load_riot_py("train", 7, "max"), load_riot_py("train", 7, "sum"), load_riot_py("pred", 7, "max"),
         load_riot_py("pred", 7, "sum"), load_riot_py("stats", 7, "max"), load_riot_py("stats", 7, "sum"),
         load_ysb_py(7)]
DAGSTAR_OPT = {"YAHOO-7": 0.00627}
for I in cases:
    if I.search_space() <= 200000:
        t = time.time(); bc, ba = brute(I); tb = time.time() - t
        out = [I.name, "space", I.search_space(), "brute %.6f (%.1fs)" % (bc, tb)]
    else:
        bc = DAGSTAR_OPT[I.name]
        out = [I.name, "space", I.search_space(), "DAG* optimum %.6f" % bc]
    r = solve(I, "pair")
    ev = I.evaluate(r["assign"])
    out.append("pair %.6f eval %.6f %.3fs" % (r["obj"], ev, r["total_s"]))
    assert abs(r["obj"] - bc) < 1e-6 * max(1, bc) and abs(ev - bc) < 1e-6 * max(1, bc), (r["obj"], ev, bc)
    print(*out)
print("ALL MATCH")
