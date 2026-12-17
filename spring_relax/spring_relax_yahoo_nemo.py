import argparse
import csv
import json
import os
import time

import networkx as nx
import numpy as np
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
# Spring relaxation parameters
# ---------------------------------------------------------------------------
k = 0.1                 
step_size = 0.5         
precision = 2           
NUM_ITERATIONS = 100    
REST_LEN = 1.0          
EPS = 1e-6              
INIT_MODE = "initial"   
                        

# Cost model
COST_FACTOR = 0.001                      
EDGE_SCALE = {"sum": 1.0, "max": 1.0}    

# Initial (currently deployed) placement, used only for the migration cost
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
    with open(filename) as f:
        return [s["siteName"] for s in json.load(f)["sites"]]


def read_links(filename):
    with open(filename) as f:
        data = json.load(f)
    G = nx.Graph()
    for link in data["links"]:
        G.add_edge(link["from"], link["to"], weight=link["latency"])
    return G


def read_costs(template, n, platforms):
    """Returns devices (column order), costs[(op, dev)] = cheapest platform cost and
    platform[(op, dev)] = that platform."""
    devices, costs, platform = None, {}, {}
    for plat in platforms:
        sheet = openpyxl.load_workbook(template.format(n=n, platform=plat), data_only=True).active
        devs = [c.value for c in sheet[1][1:] if c.value is not None]
        if devices is None:
            devices = devs
        elif set(devs) != set(devices):
            raise ValueError(f"device columns differ between platform files for n={n}")
        for row in sheet.iter_rows(min_row=2):
            op = row[0].value
            if op is None:
                continue
            for dev, cell in zip(devs, row[1:]):
                if isinstance(cell.value, (int, float)):
                    c = cell.value * COST_FACTOR
                    if (op, dev) not in costs or c < costs[(op, dev)]:
                        costs[(op, dev)] = c
                        platform[(op, dev)] = plat
    return devices, costs, platform


def mds_embed(D, dim=2):
    """Classical MDS: 2D coordinates whose distances approximate the latencies D."""
    D = (np.asarray(D, dtype=float) + np.asarray(D, dtype=float).T) / 2.0
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:dim]
    return vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))


# ---------------------------------------------------------------------------
# Spring relaxation 
# ---------------------------------------------------------------------------
def calculate_force(operator_positions, workflow_edges_idx):
    w2 = 1 - step_size
    moves = np.zeros_like(operator_positions, dtype=np.float64)
    for op1_idx, op2_idx in workflow_edges_idx:          # op1 = producer, op2 = consumer
        displacement = operator_positions[op2_idx] - operator_positions[op1_idx]
        dist = np.linalg.norm(displacement)
        if dist < EPS:                                    # coinciding operators: no force
            continue
        force_vector = k * (dist - REST_LEN) / dist * displacement   # Hooke's law, rest length
        moves[op1_idx] += np.round(step_size * force_vector, precision)
        moves[op2_idx] -= np.round(w2 * force_vector, precision)
    return moves


def spring_relaxation(operator_positions, workflow_edges_idx):
    pos = operator_positions.astype(np.float64).copy()
    frozen_at = None                                      # information only
    for iteration in range(1, NUM_ITERATIONS + 1):        
        moves = calculate_force(pos, workflow_edges_idx)
        pos += moves
        if frozen_at is None and not moves.any():
            frozen_at = iteration
        elif moves.any():
            frozen_at = None
    return pos, NUM_ITERATIONS, frozen_at


# ---------------------------------------------------------------------------
# Plan latency and migration cost
# ---------------------------------------------------------------------------
def plan_latency(mapping, operators, edges, costs, sp, aggr):
    """cost(i) = conf(i) + AGG_{p in pred(i)} (cost(p) + edge_scale * shortest_path(p, i))"""
    preds = {op: [u for u, v in edges if v == op] for op in operators}
    memo = {}

    def cost(op):
        if op not in memo:
            terms = [cost(p) + EDGE_SCALE[aggr] * sp[mapping[p]][mapping[op]] for p in preds[op]]
            agg = (sum(terms) if aggr == "sum" else max(terms)) if terms else 0.0
            memo[op] = costs[(op, mapping[op])] + agg
        return memo[op]

    sinks = [op for op in operators if not any(u == op for u, _ in edges)]
    vals = [cost(s) for s in sinks]
    return sum(vals) if aggr == "sum" else max(vals)


def migration_cost(mapping, initial, sp):
    per_op = {}
    for op, new_dev in mapping.items():
        old_dev = initial[op][0]
        per_op[op] = 0.0 if old_dev == new_dev else sp[old_dev][new_dev]
    return max(per_op.values(), default=0.0), per_op


def run_scenario(n, aggr, plot=False):
    t_start = time.perf_counter()           
    operators, edges = read_workflow(WORKFLOW_FILE)
    sites = read_network(NETWORK_FILE.format(n=n))
    G = read_links(LINKS_FILE.format(n=n))
    devices, costs, platform = read_costs(COSTS_FILE, n, PLATFORMS)

    missing = set(devices) - set(G.nodes)
    if missing:
        raise ValueError(f"devices in the xlsx without links: {sorted(missing)}")
    extra = set(devices) - set(sites)
    if extra:
        print(f"Warning: devices in the xlsx not listed in the network file: {sorted(extra)}")
    for op in operators:
        if any((op, d) not in costs for d in devices):
            raise ValueError(f"operator '{op}' cannot run on every device (n={n})")

    initial = INITIAL_PLACEMENTS[n]
    for op in operators:
        if op not in initial or initial[op][0] not in G.nodes:
            raise ValueError(f"missing or unknown initial device for '{op}' (n={n})")

    # ---- algorithm starts: coordinates -> initial positions -> relaxation -> mapping
    t_alg = time.perf_counter()

    # device coordinates
    sp_all = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    D = np.array([[sp_all[a][b] for b in devices] for a in devices])
    node_positions = mds_embed(D)

    # initial operator positions
    if INIT_MODE == "initial":
        # the deployed placement (same starting point as DAG*)
        start_dev = [devices.index(initial[op][0]) for op in operators]
    else:
        # original ETL rule: device with the best configuration of each operator
        start_dev = [min(range(len(devices)), key=lambda i: costs[(op, devices[i])]) for op in operators]
    operator_positions = node_positions[start_dev]

    op_idx = {op: i for i, op in enumerate(operators)}
    workflow_edges_idx = [(op_idx[u], op_idx[v]) for u, v in edges]

    t_relax = time.perf_counter()
    operator_positions, iterations, frozen_at = spring_relaxation(operator_positions, workflow_edges_idx)
    relax_time = time.perf_counter() - t_relax

    # map each operator to the closest network node
    best_mapping = [int(np.argmin(np.linalg.norm(node_positions - pos, axis=1))) for pos in operator_positions]
    mapping = {op: devices[best_mapping[i]] for i, op in enumerate(operators)}
    alg_time = time.perf_counter() - t_alg
    # ---- algorithm ends

    latency = plan_latency(mapping, operators, edges, costs, sp_all, aggr)
    migration, per_op_migration = migration_cost(mapping, initial, sp_all)
    total = latency + migration
    total_time = time.perf_counter() - t_start

    print(f"\n=== Yahoo | {n} devices | {aggr.upper()} | init: {INIT_MODE} | rest length: {REST_LEN} ===")
    print("Best Mapping:", best_mapping)
    for op in operators:
        old_dev, old_plat = initial[op]
        print(f"Operator: {op} \t {old_dev}:{old_plat} -----> {mapping[op]}:{platform[(op, mapping[op])]}"
              f" \t (migration: {per_op_migration[op]:.3f})")
    print(f"\nThe latency of this topology is: {latency}")
    print(f"Migration cost (max over operators): {migration}")
    print(f"End-to-end latency + migration cost: {total}")
    print(f"Number of iterations: {iterations} (fixed, as in NEMO's calc_opt); "
          + (f"no operator moved after iteration {frozen_at}" if frozen_at
             else "operators were still moving at the last iteration"))
    print(f"Execution time of the algorithm: {alg_time * 1e3:.3f} ms "
          f"(of which spring relaxation: {relax_time * 1e3:.3f} ms)")
    print(f"Execution time of the whole run (incl. reading inputs and computing costs): "
          f"{total_time * 1e3:.3f} ms")

    if plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 10))
        plt.scatter(node_positions[:, 0], node_positions[:, 1], color="blue", label="Physical Nodes")
        plt.scatter(operator_positions[:, 0], operator_positions[:, 1], color="red", label="Operators")
        for i, txt in enumerate(operators):
            plt.annotate(txt, operator_positions[i])
        for i in range(len(devices)):
            plt.annotate(i, node_positions[i])
        plt.title(f"Yahoo, {n} devices, {aggr.upper()}")
        plt.legend()
        plt.show()

    return {"workflow": "yahoo", "devices": n, "aggr": aggr, "init": INIT_MODE, "rest_len": REST_LEN, "iterations": iterations,
            "frozen_at": frozen_at if frozen_at else "", "algorithm_ms": round(alg_time * 1e3, 3),
            "relaxation_ms": round(relax_time * 1e3, 3), "total_run_ms": round(total_time * 1e3, 3),
            "latency": latency, "migration_cost": migration, "total": total,
            "mapping": json.dumps({op: [mapping[op], platform[(op, mapping[op])]] for op in operators})}


def main():
    global WORKFLOW_FILE, NETWORK_FILE, LINKS_FILE, COSTS_FILE, PLATFORMS, NUM_ITERATIONS, INIT_MODE, REST_LEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--aggr", choices=["sum", "max", "both"], default="max")
    ap.add_argument("--init", choices=["initial", "best-conf"], default=INIT_MODE,
                    help="initial: start from the deployed placement (default); "
                         "best-conf: start at each operator's lowest-latency device")
    ap.add_argument("--iterations", type=int, default=NUM_ITERATIONS,
                    help="number of iterations, always all of them (default 100, as NEMO's calc_opt)")
    ap.add_argument("--rest-len", type=float, default=REST_LEN,
                    help="spring rest length (default 1.0; 0 = NEMO's calc_opt)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--workflow", default=WORKFLOW_FILE)
    ap.add_argument("--network", default=NETWORK_FILE, help="template with {n}")
    ap.add_argument("--links", default=LINKS_FILE, help="template with {n}")
    ap.add_argument("--costs", default=COSTS_FILE, help="template with {n} and {platform}")
    ap.add_argument("--platforms", nargs="+", default=PLATFORMS)
    ap.add_argument("--out", default="spring_relax_yahoo_results.csv")
    args = ap.parse_args()

    WORKFLOW_FILE, NETWORK_FILE, LINKS_FILE, COSTS_FILE = args.workflow, args.network, args.links, args.costs
    PLATFORMS = args.platforms
    NUM_ITERATIONS = args.iterations
    INIT_MODE = args.init
    REST_LEN = args.rest_len
    aggrs = ["sum", "max"] if args.aggr == "both" else [args.aggr]

    results = []
    for n in args.sizes:
        for aggr in aggrs:
            try:
                results.append(run_scenario(n, aggr, plot=args.plot))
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