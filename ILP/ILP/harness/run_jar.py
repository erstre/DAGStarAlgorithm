import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, os, re, signal, socket, subprocess, threading, time
import jar_instances as J
from runners import ilp_subprocess

OUT = WORK + "/harness/results_jar.jsonl"
env = os.environ.get
WORKFLOWS = env("WORKFLOWS", "train,etl,stats,pred").split(",")
SIZES = [int(x) for x in env("SIZES", "1023,2047").split(",")]
MIGRATION = env("MIGRATION", "off,on").split(",")
THREADS = [int(x) for x in env("THREADS", "1,2").split(",") if x]
FORMS = env("FORMS", "pair").split(",")
SOLVERS = env("SOLVERS", "highs").split(",")
assert set(SOLVERS) <= {"highs", "cplex"}, SOLVERS
DAGSTAR = [a for a in env("DAGSTAR", "serial").split(",") if a and a != "none"]
DAGSTAR_THREADS = int(env("DAGSTAR_THREADS", "2"))
TL = int(env("TL", "1200"))
REPEAT = int(env("REPEAT", "1"))
HOST = socket.gethostname()

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["instance"], r["solver"], r.get("rep", 0)))


def record(row):
    row["host"] = HOST
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")


def run_capture(cmd, timeout):
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    killed = {"v": False}
    def kill():
        killed["v"] = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    timer = threading.Timer(timeout, kill); timer.start()
    out, err = [], []
    t1 = threading.Thread(target=lambda: out.extend(l.decode(errors="replace") for l in p.stdout))
    t2 = threading.Thread(target=lambda: err.extend(l.decode(errors="replace") for l in p.stderr))
    t1.start(); t2.start()
    _, status, ru = os.wait4(p.pid, 0)
    timer.cancel(); t1.join(); t2.join()
    return {"wall_s": time.perf_counter() - t0, "peak_rss_mb": ru.ru_maxrss / 1024.0, "timeout": killed["v"],
            "returncode": os.waitstatus_to_exitcode(status), "stdout": "".join(out), "stderr": "".join(err)}


def parse_jar(stdout):
    g = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, stdout))
    found = "OPTIMAL SOLUTION FOUND" in stdout
    total = g(r"Total Cost:\s*([-\d.Ee]+)")
    return {"found": found, "gcost": total, "total_cost": total, "real_cost": g(r"Real Cost:\s*([-\d.Ee]+)"),
            "migration_cost": g(r"Migration Cost:\s*([-\d.Ee]+)"),
            "search_s": (g(r"Execution Time:\s*([\d.]+)\s*ms") or 0) / 1000.0 if found else None,
            "iterations": g(r"Iterations:\s*(\d+)")}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


print(f"jar={J.JAR}\nbase={J.BASE}\nworkflows={WORKFLOWS} sizes={SIZES} migration={MIGRATION} solvers={SOLVERS} threads={THREADS} "
      f"forms={FORMS} dagstar={DAGSTAR} TL={TL}s repeat={REPEAT} host={HOST}", flush=True)
print(f"results file: {OUT}", flush=True)
for n in SIZES:
    checked = False
    for wf in WORKFLOWS:
        t = time.perf_counter()
        J.export(wf, n)
        inst, root = J.load_jar_instance(wf, n)
        if not checked:
            bad, missing = J.verify_tree_metric(n, {c[0] for v in inst.ops for c in inst.configs[v]})
            log(f"network {n}: jar latency table vs tree distance: {bad} mismatches, {missing} missing pairs")
            if bad or missing:
                raise SystemExit("the jar's latency table does not match the network distances")
            checked = True
        space = inst.search_space()
        log(f"{inst.name}: {len(inst.ops)} operators, {max(len(c) for c in inst.configs.values())} devices each "
            f"(loaded with the jar's parsers in {time.perf_counter() - t:.1f}s, not timed)")
        for mig in MIGRATION:
            tag = "-mig" if mig == "on" else ""
            for rep in range(REPEAT):
                for sv in SOLVERS:
                  for form in FORMS:
                    for th in THREADS:
                        solver = ("ilp" if sv == "highs" else "cplex") + f"-{form}-t{th}{tag}"
                        if (inst.name, solver, rep) in done:
                            continue
                        spec = {"family": "riot_jar", "wf": wf, "n": n, "solver": form if sv == "highs" else "cplex-" + form,
                                "mig": mig == "on", "theta": None, "time_limit": TL, "threads": th}
                        r = ilp_subprocess(spec, TL)
                        row = {"instance": inst.name, "solver": solver, "space": space, "threads": th, "rep": rep, **r}
                        res = r.get("result") or {}
                        if res.get("plan"):
                            row["jar_eval"] = J.jar_eval(wf, n, res["plan"], os.path.join(J.EXPORT_DIR, "plan_check.txt"))
                        record(row)
                        log(f"{inst.name + tag:20s} {'HiGHS' if sv == 'highs' else 'CPLEX'} {form} {th} thr: {res.get('status', 'crash/timeout')}  "
                            f"obj={res.get('obj')}  time={1000 * res.get('total_s', float('nan')):.1f} ms  "
                            f"jar check={row.get('jar_eval')}")
                for algo in DAGSTAR:
                    solver = ("dagjar-serial" if algo == "serial" else f"dagjar-parallel-t{DAGSTAR_THREADS}") + tag
                    if (inst.name, solver, rep) in done:
                        continue
                    cmd = ["java", f"-Xmx{J.XMX}", "-jar", J.JAR, "--workflow", wf, "--size", str(n),
                           "--algo", algo, "--threads", str(DAGSTAR_THREADS), "--rootplan", "hardcoded",
                           "--include-migration", "true" if mig == "on" else "false", "--base", J.BASE]
                    r = run_capture(cmd, TL + 600)
                    res = parse_jar(r["stdout"])
                    row = {"instance": inst.name, "solver": solver, "space": space, "rep": rep,
                           "wall_s": r["wall_s"], "peak_rss_mb": r["peak_rss_mb"], "timeout": r["timeout"],
                           "returncode": 0 if res["found"] else r["returncode"], "result": res}
                    if not res["found"]:
                        row["err_tail"] = "\n".join(l for l in (r["stdout"] + r["stderr"]).splitlines()
                                                    if "Device:" not in l)[-1500:]
                    record(row)
                    log(f"{inst.name + tag:20s} DAG* jar {algo}: found={res['found']}  total={res['total_cost']}  "
                        f"time={None if res['search_s'] is None else 1000 * res['search_s']} ms  "
                        f"(rc={r['returncode']}, {r['peak_rss_mb']:.0f} MB)")
print("ALL RUNS DONE", flush=True)
