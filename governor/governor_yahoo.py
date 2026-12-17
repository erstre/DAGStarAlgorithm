import argparse
import csv
import json
import os
import time

import networkx as nx
import openpyxl

# ---------------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------------
WORKFLOW_FILE = "yahoo_workflow.json"
NETWORK_FILE = "fitiot/{n}/network_{n}_1.json"
LINKS_FILE = "fitiot/{n}/links_{n}_1.json"
COSTS_FILE = "yahoo_dataset/yahoo_xlsx/{platform}/yahoo_{n}_{platform}.xlsx"

SIZES = [7, 15, 31, 127, 196]
PLATFORMS = ["flink", "java", "python"]

# ---------------------------------------------------------------------------
# Governor.java constants
# ---------------------------------------------------------------------------
CLOUD_IDENTIFIER = "cloud"
RANDOM_SEED = 7                          

COST_FACTOR = 0.001                      
EDGE_SCALE = {"sum": 1.0, "max": 1.0}    

# Initial (deployed) placement, used for the migration cost
INITIAL_PLACEMENTS = {
    7: {
        "aggregation": ("a8-165.grenoble", "java"),
        "filter": ("a8-171.grenoble", "python"),
        "join": ("a8-183.grenoble", "python"),
        "map": ("a8-183.grenoble", "java"),
        "redis-source": ("a8-171.grenoble", "java"),
        "sink": ("a8-126.grenoble", "java"),
        "source": ("a8-165.grenoble", "python"),
    },
    15: {
        "aggregation": ("a8-126.grenoble", "java"),
        "filter": ("a8-119.grenoble", "python"),
        "join": ("a8-190.grenoble", "python"),
        "map": ("a8-81.grenoble", "java"),
        "redis-source": ("a8-119.grenoble", "java"),
        "sink": ("a8-119.grenoble", "java"),
        "source": ("a8-134.grenoble", "python"),
    },
    31: {
        "aggregation": ("a8-134.grenoble", "java"),
        "filter": ("a8-153.grenoble", "python"),
        "join": ("a8-212.grenoble", "python"),
        "map": ("a8-156.grenoble", "java"),
        "redis-source": ("a8-165.grenoble", "java"),
        "sink": ("a8-43.grenoble", "java"),
        "source": ("a8-152.grenoble", "python"),
    },
    127: {
        "aggregation": ("a8-82.grenoble", "java"),
        "filter": ("a8-38.grenoble", "python"),
        "join": ("a8-134.grenoble", "python"),
        "map": ("a8-142.grenoble", "java"),
        "redis-source": ("a8-123.grenoble", "java"),
        "sink": ("a8-175.grenoble", "java"),
        "source": ("a8-227.grenoble", "python"),
    },
    196: {
        "aggregation": ("rpi3-2.grenoble", "flink"),
        "filter": ("a8-4.grenoble", "python"),
        "join": ("a8-178.grenoble", "python"),
        "map": ("a8-118.grenoble", "java"),
        "redis-source": ("a8-61.grenoble", "java"),
        "sink": ("a8-193.grenoble", "java"),
        "source": ("a8-216.grenoble", "python"),
    },
}


class JavaRandom:
    MULT, ADD, MASK = 0x5DEECE66D, 0xB, (1 << 48) - 1

    def __init__(self, seed):
        self.seed = (seed ^ self.MULT) & self.MASK

    def _next(self, bits):
        self.seed = (self.seed * self.MULT + self.ADD) & self.MASK
        return self.seed >> (48 - bits)

    def next_int(self, bound):
        if bound <= 0:
            raise ValueError("bound must be positive")
        if bound & (bound - 1) == 0:                       # power of two
            return (bound * self._next(31)) >> 31
        while True:
            bits = self._next(31)
            val = bits % bound
            if bits - val + (bound - 1) < (1 << 31):       # no int overflow in Java
                return val


# ---------------------------------------------------------------------------
# Input readers
# ---------------------------------------------------------------------------
def read_workflow(filename):
    """Return operator names and data-flow edges (producer -> consumer)."""
    with open(filename) as f:
        data = json.load(f)
    id2name = {op["id"]: op["name"] for op in data["operators"]}
    operators = [op["name"] for op in data["operators"]]
    edges = [(id2name[e["from"]], id2name[e["to"]]) for e in data["edges"]]
    # The Yahoo JSON lists edges sink -> ... -> source; flip them to data-flow order.
    sources = [op for op in operators if "source" in op]
    if sources and any(any(v == s for _, v in edges) for s in sources):
        edges = [(v, u) for u, v in edges]
    return operators, edges


def read_network(filename):
    """Return {site: [available platforms]} in file order (aperol's sitePlatformMapping)."""
    with open(filename) as f:
        data = json.load(f)
    return {s["siteName"]: [p["platformName"] for p in s["availablePlatforms"]] for s in data["sites"]}


def read_links(filename):
    """Topology graph (CompetitorUtil.createTopologyGraph)."""
    with open(filename) as f:
        data = json.load(f)
    G = nx.Graph()
    for link in data["links"]:
        G.add_edge(link["from"], link["to"], weight=link["latency"])
    return G


def read_costs(template, n, platforms):
    """Returns costs[(op, dev, platform)]."""
    costs = {}
    for plat in platforms:
        sheet = openpyxl.load_workbook(template.format(n=n, platform=plat), data_only=True).active
        devs = [c.value for c in sheet[1][1:] if c.value is not None]
        for row in sheet.iter_rows(min_row=2):
            op = row[0].value
            if op is None:
                continue
            for dev, cell in zip(devs, row[1:]):
                if isinstance(cell.value, (int, float)) and cell.value != -1:
                    costs[(op, dev, plat)] = cell.value * COST_FACTOR
    return costs



def topological_order(operators, edges):
    """DFS from the operators in alphabetical order (aperol inserts the vertices sorted by
    name), following producer -> consumer edges; post-order reversed."""
    children = {op: [v for u, v in edges if u == op] for op in operators}
    visited, ordered = set(), []

    def visit(v):
        visited.add(v)
        for adj in children[v]:
            if adj not in visited:
                visit(adj)
        ordered.append(v)

    for v in sorted(operators):
        if v not in visited:
            visit(v)
    ordered.reverse()
    return ordered


# ---------------------------------------------------------------------------
# Governor.execute / placeOperatorsUniformly
# ---------------------------------------------------------------------------
def place_operators_uniformly(best_path, topo, site_platforms):
    operator_cnt, device_cnt = len(topo), len(best_path)
    if device_cnt == 0:
        raise ValueError("bestPathVertexList must contain at least one device")
    base_load, extra = operator_cnt // device_cnt, operator_cnt % device_cnt
    rnd = JavaRandom(RANDOM_SEED)

    plan = {}
    device_idx, placed_on_device = 0, 0
    quota = base_load + (1 if extra > 0 else 0)
    if extra > 0:
        extra -= 1
    for op in topo:
        site = best_path[device_idx]
        platforms = site_platforms.get(site)
        if not platforms:
            raise ValueError(f"No platforms found for site {site}")
        platform = platforms[rnd.next_int(len(platforms))]
        plan[op] = (site, platform)

        placed_on_device += 1
        if placed_on_device == quota and device_idx < device_cnt - 1:
            device_idx += 1
            placed_on_device = 0
            quota = base_load + (1 if extra > 0 else 0)
            if extra > 0:
                extra -= 1
    return plan


def governor(G, operators, edges, site_platforms):
    root = next((v for v in G.nodes if CLOUD_IDENTIFIER in v), None)
    if root is None:
        raise ValueError("No cloud node found in the topology graph")
    leaves = [v for v in G.nodes if v != root and G.degree(v) == 1]

    best_latency, best_path = float("inf"), None
    for leaf in leaves:
        latency, path = nx.single_source_dijkstra(G, leaf, root, weight="weight")
        if latency < best_latency:
            best_latency, best_path = latency, path
    if not best_path:
        raise ValueError("No valid path found from any leaf to the root")

    topo = topological_order(operators, edges)
    plan = place_operators_uniformly(best_path, topo, site_platforms)
    return plan, best_path, best_latency, len(leaves), topo


# ---------------------------------------------------------------------------
# Plan latency and migration cost
# ---------------------------------------------------------------------------
def plan_latency(plan, operators, edges, costs, sp, aggr):
    preds = {op: [u for u, v in edges if v == op] for op in operators}
    memo = {}

    def cost(op):
        if op not in memo:
            dev, plat = plan[op]
            if (op, dev, plat) not in costs:
                raise ValueError(f"no cost for {op} on {dev} with {plat}")
            terms = [cost(p) + EDGE_SCALE[aggr] * sp[plan[p][0]][dev] for p in preds[op]]
            agg = (sum(terms) if aggr == "sum" else max(terms)) if terms else 0.0
            memo[op] = costs[(op, dev, plat)] + agg
        return memo[op]

    sinks = [op for op in operators if not any(u == op for u, _ in edges)]
    vals = [cost(s) for s in sinks]
    return sum(vals) if aggr == "sum" else max(vals)


def migration_cost(plan, initial, sp):
    per_op = {}
    for op, (new_dev, _) in plan.items():
        old_dev = initial[op][0]
        per_op[op] = 0.0 if old_dev == new_dev else sp[old_dev][new_dev]
    return max(per_op.values(), default=0.0), per_op



def run_scenario(n, aggr):
    t_start = time.perf_counter()                
    operators, edges = read_workflow(WORKFLOW_FILE)
    site_platforms = read_network(NETWORK_FILE.format(n=n))
    costs = read_costs(COSTS_FILE, n, PLATFORMS)

    initial = INITIAL_PLACEMENTS[n]
    for op in operators:
        if op not in initial or initial[op][0] not in site_platforms:
            raise ValueError(f"missing or unknown initial device for '{op}' (n={n})")

    # ---- algorithm starts (Governor.execute: topology graph -> best path -> placement)
    t_alg = time.perf_counter()
    G = read_links(LINKS_FILE.format(n=n))
    plan, best_path, best_latency, n_leaves, topo = governor(G, operators, edges, site_platforms)
    alg_time = time.perf_counter() - t_alg
    # ---- algorithm ends

    sp_all = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    latency = plan_latency(plan, operators, edges, costs, sp_all, aggr)
    migration, per_op_migration = migration_cost(plan, initial, sp_all)
    total = latency + migration
    total_time = time.perf_counter() - t_start

    print(f"\n=== Yahoo | {n} devices | {aggr.upper()} | Governor ===")
    print(f"Best path (leaf -> cloud, latency {best_latency:.3f}): {best_path}")
    print(f"Operators in topological order: {topo}")
    for op in operators:
        old_dev, old_plat = initial[op]
        print(f"Operator: {op} \t {old_dev}:{old_plat} -----> {plan[op][0]}:{plan[op][1]}"
              f" \t (migration: {per_op_migration[op]:.3f})")
    print(f"\nThe latency of this topology is: {latency}")
    print(f"Migration cost (max over operators): {migration}")
    print(f"End-to-end latency + migration cost: {total}")
    print(f"Paths evaluated (one Dijkstra per leaf): {n_leaves}")
    print(f"Execution time of the algorithm: {alg_time * 1e3:.3f} ms")
    print(f"Execution time of the whole run (incl. reading inputs and computing costs): "
          f"{total_time * 1e3:.3f} ms")

    return {"workflow": "yahoo", "devices": n, "aggr": aggr, "paths_evaluated": n_leaves,
            "best_path": " > ".join(best_path), "algorithm_ms": round(alg_time * 1e3, 3),
            "total_run_ms": round(total_time * 1e3, 3),
            "latency": latency, "migration_cost": migration, "total": total,
            "mapping": json.dumps({op: list(plan[op]) for op in operators})}


def main():
    global WORKFLOW_FILE, NETWORK_FILE, LINKS_FILE, COSTS_FILE, PLATFORMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--aggr", choices=["sum", "max", "both"], default="max")
    ap.add_argument("--workflow", default=WORKFLOW_FILE)
    ap.add_argument("--network", default=NETWORK_FILE, help="template with {n}")
    ap.add_argument("--links", default=LINKS_FILE, help="template with {n}")
    ap.add_argument("--costs", default=COSTS_FILE, help="template with {n} and {platform}")
    ap.add_argument("--platforms", nargs="+", default=PLATFORMS)
    ap.add_argument("--out", default="governor_banelas_yahoo_results.csv")
    args = ap.parse_args()

    WORKFLOW_FILE, NETWORK_FILE, LINKS_FILE, COSTS_FILE = args.workflow, args.network, args.links, args.costs
    PLATFORMS = args.platforms
    aggrs = ["sum", "max"] if args.aggr == "both" else [args.aggr]

    results = []
    for n in args.sizes:
        for aggr in aggrs:
            try:
                results.append(run_scenario(n, aggr))
            except FileNotFoundError as e:
                print(f"\n=== Yahoo | {n} devices | {aggr.upper()} === skipped: {e}")

    if results:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"\nSummary written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()