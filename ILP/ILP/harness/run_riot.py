import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, os, socket, time
from runners import ilp_subprocess

OUT = WORK + "/harness/results_riot.jsonl"
env = os.environ.get
SOLVERS = env("SOLVERS", "highs,cplex").split(",")
assert set(SOLVERS) <= {"highs", "cplex"}, SOLVERS
FORMS = env("FORMS", "pair").split(",")
WORKFLOWS = env("WORKFLOWS", "train,etl,stats,pred").split(",")
SIZES = [int(x) for x in env("SIZES", "7,15,31").split(",")]
AGGR = env("AGGR", "max,sum").split(",")
THREADS = int(env("THREADS")) if env("THREADS") else None
TL = int(env("TL", "1200"))
REPEAT = int(env("REPEAT", "1"))
HOST = socket.gethostname()

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["instance"], r["solver"], r.get("rep", 0)))

jobs = [(n, wf, ag, rep, sv, form) for n in SIZES for wf in WORKFLOWS for ag in AGGR for rep in range(REPEAT)
        for sv in SOLVERS for form in FORMS]
print(f"RIoTBench: solvers={SOLVERS} forms={FORMS} workflows={WORKFLOWS} sizes={SIZES} aggr={AGGR} "
      f"threads={THREADS or 'default'} TL={TL}s repeat={REPEAT} host={HOST}", flush=True)
print(f"results file: {OUT}", flush=True)
for i, (n, wf, ag, rep, sv, form) in enumerate(jobs, 1):
    inst = f"{wf.upper()}-{n}-{ag}"
    key = ("ilp-" if sv == "highs" else "cplex-") + form
    if (inst, key, rep) in done:
        continue
    spec = {"family": "riot_py", "wf": wf, "n": n, "aggr": ag, "mig": False, "theta": None, "time_limit": TL,
            "threads": THREADS, "solver": form if sv == "highs" else "cplex-" + form}
    r = ilp_subprocess(spec, TL)
    row = {"instance": inst, "solver": key, "rep": rep, "threads": THREADS, "host": HOST, **r}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    res = r.get("result") or {}
    t = res.get("total_s")
    print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {inst:14s} {key:11s} {res.get('status', 'crash/timeout'):20s} "
          f"obj={res.get('obj')}  time={'' if t is None else f'{1000 * t:.1f} ms'}", flush=True)
print("ALL RIOT RUNS DONE", flush=True)
