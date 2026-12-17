import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import os, subprocess
from collections import deque
from instances import Instance

JAR = os.path.abspath(os.environ.get("ILP_JAR", os.path.join(WORK, "dagstar.jar")))
BASE = os.path.abspath(os.environ.get("ILP_JAR_BASE", os.path.join(WORK, "test-files"))) + "/"
BRIDGE = os.path.join(WORK, "jar_bridge", "build")
EXPORT_DIR = os.path.join(WORK, "jar_instances")
XMX = os.environ.get("JAVA_XMX", "8g")


def java_cmd(*args):
    return ["java", f"-Xmx{XMX}", "-cp", f"{JAR}{os.pathsep}{BRIDGE}", "JarBridge", *map(str, args)]


def export_path(wf, n):
    return os.path.join(EXPORT_DIR, f"{wf}_{n}.txt")


def export(wf, n):
    p = export_path(wf, n)
    if not os.path.exists(p):
        os.makedirs(EXPORT_DIR, exist_ok=True)
        r = subprocess.run(java_cmd("export", wf, n, BASE, "hardcoded", p + ".tmp"), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"JarBridge export {wf} {n} failed:\n{r.stderr[-2000:]}")
        os.replace(p + ".tmp", p)
    return p


def jar_eval(wf, n, plan, path):
    with open(path, "w") as f:
        for v, (d, pl) in plan.items():
            f.write(f"{v} {d} {pl}\n")
    r = subprocess.run(java_cmd("eval", wf, n, BASE, "hardcoded", path), capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("JAR_EVAL "):
            kv = dict(x.split("=") for x in line.split()[1:])
            return {"real_cost": float(kv["real_cost"]), "migration_cost": float(kv["migration_cost"])}
    return {"error": (r.stdout + r.stderr)[-500:]}


def read_export(path):
    ops, preds, configs, root = [], {}, {}, {}
    cur = None
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "OP":
            cur = t[1]; ops.append(cur); preds[cur] = []; configs[cur] = []
        elif t[0] == "CONF":
            c = float(t[3])
            if c < 1e300:
                configs[cur].append((t[1], t[2], c))
        elif t[0] == "EDGE":
            preds[t[2]].append(t[1])
        elif t[0] == "ROOT":
            root[t[1]] = t[2]
    return ops, preds, configs, root


def read_links(n):
    pairs = []
    for line in open(f"{BASE}net_{n}/network_{n}_1_links.txt"):
        line = line.strip()
        if "=" in line and not line.startswith("["):
            k, v = line.split("=")
            a, b = k.split(":")
            pairs.append((a.strip(), b.strip(), float(v)))
    adj = {}
    for a, b, w in pairs:
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))
    assert len(pairs) == len(adj) - 1, f"network_{n}_1_links.txt is not a tree"
    root = "cloud" if "cloud" in adj else next(iter(adj))
    tree, seen, stack = {}, {root}, [root]
    while stack:
        u = stack.pop()
        for v, w in adj[u]:
            if v not in seen:
                seen.add(v); tree[v] = (u, w); stack.append(v)
    assert len(seen) == len(adj), f"network_{n}_1_links.txt is not connected"
    return tree, adj


def read_pair_lat(n):
    pm = {}
    for line in open(f"{BASE}net_{n}/network_{n}_1_pair_lat.txt"):
        line = line.strip()
        if not line or line.startswith("["):
            continue
        kv = line.split("=")
        if len(kv) != 2:
            continue
        ab = kv[0].split(":")
        if len(ab) != 2:
            continue
        pm.setdefault(ab[0].strip(), {})[ab[1].strip()] = float(kv[1].strip())
    return pm


def verify_tree_metric(n, devices):
    _, adj = read_links(n)
    pm = read_pair_lat(n)
    devs = sorted(devices)
    bad = missing = 0
    for a in devs:
        dist, q = {a: 0.0}, deque([a])
        while q:
            u = q.popleft()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + w; q.append(v)
        row = pm.get(a, {})
        for b in devs:
            if a != b:
                if b not in row:
                    missing += 1
                elif abs(row[b] - dist[b]) > 1e-6 * max(1.0, dist[b]):
                    bad += 1
    return bad, missing


def load_jar_instance(wf, n):
    ops, preds, configs, root = read_export(export(wf, n))
    tree, adj = read_links(n)
    inst = Instance(f"{wf.upper()}-{n}-jar", "riot_jar", ops, preds, configs, sorted(adj), tree, 1.0, "max",
                    {"wf": wf, "n": n})
    return inst, root
