import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, os, socket, time
from runners import ilp_subprocess

OUT = WORK + "/harness/results_yahoo.jsonl"
env = os.environ.get
SOLVERS = env("SOLVERS", "highs,cplex").split(",")
assert set(SOLVERS) <= {"highs", "cplex"}, SOLVERS
SIZES = [int(x) for x in env("SIZES", "7,15,31,127,196").split(",")]
MIGRATION = env("MIGRATION", "off,on").split(",")
FORMS = env("FORMS", "pair").split(",")
THREADS = int(env("THREADS")) if env("THREADS") else None
TL = int(env("TL", "1200"))
REPEAT = int(env("REPEAT", "1"))
HOST = socket.gethostname()

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["instance"], r["solver"], r.get("rep", 0)))

jobs = []
for n in SIZES:
    for mig in MIGRATION:
        tag = "-mig" if mig == "on" else ""
        for rep in range(REPEAT):
            for sv in SOLVERS:
                for form in FORMS:
                    key = ("ilp-" if sv == "highs" else "cplex-") + form + tag
                    jobs.append((n, mig, rep, sv, form, key))
print(f"YAHOO: solvers={SOLVERS} sizes={SIZES} migration={MIGRATION} forms={FORMS} threads={THREADS or 'default'} "
      f"TL={TL}s repeat={REPEAT} host={HOST}", flush=True)
print(f"results file: {OUT}", flush=True)
for i, (n, mig, rep, sv, form, key) in enumerate(jobs, 1):
    inst = f"YAHOO-{n}"
    if (inst, key, rep) in done:
        continue
    spec = {"family": "ysb_py", "n": n, "mig": mig == "on", "theta": None, "time_limit": TL, "threads": THREADS,
            "solver": form if sv == "highs" else "cplex-" + form}
    r = ilp_subprocess(spec, TL)
    row = {"instance": inst, "solver": key, "rep": rep, "threads": THREADS, "host": HOST, **r}
    if mig == "on":
        row["prev_plan"] = "per-size-v1"
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    res = r.get("result") or {}
    t = res.get("total_s")
    print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {inst:10s} {key:16s} {res.get('status', 'crash/timeout'):20s} "
          f"obj={res.get('obj')}  time={'' if t is None else f'{1000 * t:.1f} ms'}", flush=True)
print("ALL YAHOO RUNS DONE", flush=True)
