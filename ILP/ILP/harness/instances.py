import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, REPO
import json
from dataclasses import dataclass, field
import pandas as pd

HARN = WORK + "/harness"


@dataclass
class Instance:
    name: str
    family: str
    ops: list
    preds: dict
    configs: dict
    devices: list
    tree: dict
    com_mult: float = 1.0
    aggr: str = "max"
    meta: dict = field(default_factory=dict)

    def _prep(self):
        if hasattr(self, "_depth"):
            return
        depth, rootdist = {}, {}
        def d(v):
            if v in depth:
                return depth[v]
            if v not in self.tree:
                depth[v], rootdist[v] = 0, 0.0
            else:
                p, w = self.tree[v]
                d(p)
                depth[v], rootdist[v] = depth[p] + 1, rootdist[p] + w
            return depth[v]
        for v in self.devices:
            d(v)
        self._depth, self._rootdist = depth, rootdist
        self._cache = {}

    def lca(self, a, b):
        self._prep()
        while a != b:
            if self._depth[a] >= self._depth[b]:
                a = self.tree[a][0]
            else:
                b = self.tree[b][0]
        return a

    def dist(self, a, b):
        if a == b:
            return 0.0
        key = (a, b) if a < b else (b, a)
        self._prep()
        if key in self._cache:
            return self._cache[key]
        l = self.lca(a, b)
        v = (self._rootdist[a] + self._rootdist[b] - 2 * self._rootdist[l]) * self.com_mult
        self._cache[key] = v
        return v

    def raw_dist(self, a, b):
        return 0.0 if a == b else self.dist(a, b) / self.com_mult

    @property
    def succs(self):
        s = {v: [] for v in self.ops}
        for v in self.ops:
            for p in self.preds[v]:
                s[p].append(v)
        return s

    @property
    def sinks(self):
        s = self.succs
        return [v for v in self.ops if not s[v]]

    def topo(self):
        out, seen = [], set()
        def visit(v):
            if v in seen:
                return
            for p in self.preds[v]:
                visit(p)
            seen.add(v)
            out.append(v)
        for v in self.ops:
            visit(v)
        return out

    def search_space(self):
        n = 1
        for v in self.ops:
            n *= len(self.configs[v])
        return n

    def evaluate(self, assign, mig_prev=None):
        R = {}
        for v in self.topo():
            dev, _, c = self.configs[v][assign[v]]
            if not self.preds[v]:
                agg = 0.0
            else:
                terms = [R[p] + self.dist(self.configs[p][assign[p]][0], dev) for p in self.preds[v]]
                agg = max(terms) if self.aggr == "max" else sum(terms)
            R[v] = c + agg
        sinks = [R[s] for s in self.sinks]
        cost = max(sinks) if self.aggr == "max" else sum(sinks)
        if mig_prev is not None:
            cost += max(self.raw_dist(self.configs[v][assign[v]][0], mig_prev[v]) for v in self.ops)
        return cost


def _tree_from_links(pairs):
    adj = {}
    for a, b, w in pairs:
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))
    root = next((v for v in adj if v == "cloud" or v.endswith(".cloud")), next(iter(adj)))
    tree, stack, seen = {}, [root], {root}
    while stack:
        u = stack.pop()
        for v, w in adj[u]:
            if v not in seen:
                seen.add(v)
                tree[v] = (u, float(w))
                stack.append(v)
    assert len(seen) == len(adj), "network is not connected"
    assert len(pairs) == len(adj) - 1, "network is not a tree"
    return tree, root


PRED_EDGES = [
    ("source", "senMLParse"), ("source", "blobRead"), ("senMLParse", "decisionTree"),
    ("senMLParse", "multiVarLinearReg"), ("senMLParse", "average"), ("blobRead", "decisionTree"),
    ("blobRead", "multiVarLinearReg"), ("multiVarLinearReg", "errorEstimate"),
    ("average", "errorEstimate"), ("errorEstimate", "mqttPublish"), ("decisionTree", "mqttPublish"),
    ("mqttPublish", "sink")]


def write_pred_workflow_json(path):
    names = ["sink", "mqttPublish", "errorEstimate", "decisionTree", "multiVarLinearReg",
             "average", "blobRead", "senMLParse", "source"]
    ids = {n: i + 1 for i, n in enumerate(names)}
    df = pd.read_excel(f"{REPO}/datasets/pred_7_dataflow.xlsx")
    cloud_only = {r.iloc[0] for _, r in df.iterrows() if all(v == -1 for v in r.iloc[2:]) and r.iloc[1] != -1}
    data = {"operators": [{"id": ids[n], "name": n, "fixed": n in cloud_only} for n in names],
            "edges": [{"from": ids[b], "to": ids[a]} for a, b in PRED_EDGES]}
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return path


def riot_py_workflow_path(wf):
    if wf == "pred":
        return write_pred_workflow_json(f"{HARN}/pred_workflow.json")
    return f"{REPO}/{wf}_workflow.json"


def load_riot_py(wf, n, aggr, mult_factor=100.0, com_mult=1.0):
    net = json.load(open(f"{REPO}/network_sample/{wf}_dataflow/{n}_1/network_{n}_1.json"))
    sites = [s["siteName"] for s in net["sites"]]
    links = json.load(open(f"{REPO}/network_sample/{wf}_dataflow/{n}_1/links_{n}_1.json"))["links"]
    tree, _ = _tree_from_links([(l["from"], l["to"], l["latency"]) for l in links])
    wjson = json.load(open(riot_py_workflow_path(wf)))
    id2name = {o["id"]: o["name"] for o in wjson["operators"]}
    fixed = {o["name"]: o["fixed"] for o in wjson["operators"]}
    preds = {o["name"]: [] for o in wjson["operators"]}
    for e in wjson["edges"]:
        preds[id2name[e["from"]]].append(id2name[e["to"]])
    df = pd.read_excel(f"{REPO}/datasets/{wf}_{n}_dataflow.xlsx")
    cols = [str(c).strip() for c in df.columns[1:]]
    assert cols == sites, (cols[:3], sites[:3])
    configs = {}
    for _, r in df.iterrows():
        op = r.iloc[0]
        if op not in preds:
            continue
        costs = list(r.iloc[1:])
        if fixed[op]:
            configs[op] = [(sites[0], "BDP_1", float(costs[0]) * mult_factor)]
        else:
            configs[op] = [(s, "BDP_1", float(c) * mult_factor) for s, c in zip(sites, costs) if c != -1]
    ops = list(preds)
    return Instance(f"{wf.upper()}-{n}-{aggr}", "riot_py", ops, preds, configs, sites, tree,
                    com_mult, aggr, {"wf": wf, "n": n})


YSB_PREV_BY_N = {
    7: {"aggregation": "a8-165.grenoble", "filter": "a8-171.grenoble", "join": "a8-183.grenoble", "map": "a8-183.grenoble", "redis-source": "a8-171.grenoble", "sink": "a8-126.grenoble", "source": "a8-165.grenoble"},
    15: {"aggregation": "a8-126.grenoble", "filter": "a8-119.grenoble", "join": "a8-190.grenoble", "map": "a8-81.grenoble", "redis-source": "a8-119.grenoble", "sink": "a8-119.grenoble", "source": "a8-134.grenoble"},
    31: {"aggregation": "a8-134.grenoble", "filter": "a8-153.grenoble", "join": "a8-212.grenoble", "map": "a8-156.grenoble", "redis-source": "a8-165.grenoble", "sink": "a8-43.grenoble", "source": "a8-152.grenoble"},
    127: {"aggregation": "a8-82.grenoble", "filter": "a8-38.grenoble", "join": "a8-134.grenoble", "map": "a8-142.grenoble", "redis-source": "a8-123.grenoble", "sink": "a8-175.grenoble", "source": "a8-227.grenoble"},
    196: {"aggregation": "rpi3-2.grenoble", "filter": "a8-4.grenoble", "join": "a8-178.grenoble", "map": "a8-118.grenoble", "redis-source": "a8-61.grenoble", "sink": "a8-193.grenoble", "source": "a8-216.grenoble"},
}
YSB_PREV = YSB_PREV_BY_N[31]


def load_ysb_py(n, mult_factor=0.001, com_mult=1.0):
    net = json.load(open(f"{REPO}/network_sample/fitiot/{n}/network_{n}_1.json"))
    sites = [s["siteName"] for s in net["sites"]]
    links = json.load(open(f"{REPO}/network_sample/fitiot/{n}/links_{n}_1.json"))["links"]
    tree, _ = _tree_from_links([(l["from"], l["to"], l["latency"]) for l in links])
    wjson = json.load(open(f"{REPO}/yahoo_workflow.json"))
    id2name = {o["id"]: o["name"] for o in wjson["operators"]}
    preds = {o["name"]: [] for o in wjson["operators"]}
    for e in wjson["edges"]:
        preds[id2name[e["from"]]].append(id2name[e["to"]])
    cost = {}
    for fw in ["python", "flink", "java"]:
        df = pd.read_excel(f"{REPO}/datasets/yahoo_xlsx/{fw}/yahoo_{n}_{fw}.xlsx")
        for _, r in df.iterrows():
            for s, c in zip(sites, list(r.iloc[1:])):
                if c == -1:
                    continue
                cost[(r.iloc[0], fw, s)] = float(c) * mult_factor
    configs = {}
    for op in preds:
        configs[op] = [(s, fw, cost[(op, fw, s)]) for s in sites for fw in ["python", "flink", "java"]
                       if not (fw == "flink" and s[:2] == "a8")]
    return Instance(f"YAHOO-{n}", "ysb_py", list(preds), preds, configs, sites, tree,
                    com_mult, "max", {"n": n})
