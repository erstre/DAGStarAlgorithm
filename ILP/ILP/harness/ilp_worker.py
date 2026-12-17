import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import sys, json
from instances import load_riot_py, load_ysb_py, YSB_PREV_BY_N
from ilp import solve


def load(spec):
    fam = spec["family"]
    if fam == "riot_py":
        return load_riot_py(spec["wf"], spec["n"], spec["aggr"])
    if fam == "ysb_py":
        return load_ysb_py(spec["n"])
    if fam == "riot_jar":
        from jar_instances import load_jar_instance
        inst, root = load_jar_instance(spec["wf"], spec["n"])
        inst.meta["root"] = root
        return inst
    raise ValueError(fam)


spec = json.loads(sys.argv[1])
inst = load(spec)
if spec["family"] == "riot_jar":
    mig_prev = inst.meta["root"] if spec.get("mig") else None
else:
    mig_prev = YSB_PREV_BY_N[spec["n"]] if spec.get("mig") else None
theta = spec.get("theta")
if spec["solver"].startswith("cplex-"):
    from ilp import solve_cplex
    r = solve_cplex(inst, spec["solver"].split("-", 1)[1], spec.get("time_limit", 1800), spec.get("threads"), mig_prev, theta)
else:
    r = solve(inst, spec["solver"], spec.get("time_limit", 1800), spec.get("threads"), mig_prev, theta)
if r.get("assign") is not None:
    r["eval"] = inst.evaluate(r["assign"], mig_prev)
    r["plan"] = {v: list(inst.configs[v][c][:2]) for v, c in r["assign"].items()}
    r["latency"] = inst.evaluate(r["assign"])
    if mig_prev is not None:
        r["migration"] = max(inst.raw_dist(inst.configs[v][r["assign"][v]][0], mig_prev[v]) for v in inst.ops)
    r.pop("assign")
r["search_space"] = float(inst.search_space())
sys.stderr.write("ILP_RESULT " + json.dumps(r) + "\n")
