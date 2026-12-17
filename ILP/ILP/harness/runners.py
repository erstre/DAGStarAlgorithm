import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import os, sys, json, subprocess, threading, time, signal

HARN = WORK + "/harness"


def run_measured(cmd, cwd, env=None, timeout=1800):
    e = dict(os.environ)
    if env:
        e.update({k: str(v) for k, v in env.items()})
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         start_new_session=True)
    killed = {"v": False}
    def watchdog():
        killed["v"] = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    timer = threading.Timer(timeout, watchdog)
    timer.start()
    err_chunks = []
    def reader():
        for line in p.stderr:
            err_chunks.append(line.decode(errors="replace"))
    rt = threading.Thread(target=reader); rt.start()
    _, status, ru = os.wait4(p.pid, 0)
    timer.cancel(); rt.join()
    wall = time.perf_counter() - t0
    return {"wall_s": wall, "peak_rss_mb": ru.ru_maxrss / 1024.0, "timeout": killed["v"],
            "returncode": os.waitstatus_to_exitcode(status), "stderr": "".join(err_chunks)}


def parse_result(stderr, tag):
    for line in stderr.splitlines():
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1:])
    return None


def ilp_subprocess(spec, timeout=1800):
    r = run_measured([sys.executable, "-I", f"{HARN}/ilp_worker.py", json.dumps(spec)], HARN, None, timeout + 120)
    r["result"] = parse_result(r["stderr"], "ILP_RESULT")
    if r["result"] is None:
        r["err_tail"] = r["stderr"][-1500:]
    r.pop("stderr")
    return r

