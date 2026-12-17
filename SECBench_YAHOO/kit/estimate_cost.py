"""Estimated cost of a YAHOO plan under the DAG* cost model (aggr = max, no migration), FIT IoT-LAB profiles.
L(op) = proc(op, dev) + max over upstream u of (L(u) + path latency(dev_u, dev)); plan cost = L(sink); co-located -> 0.
Usage: python3 estimate_cost.py plans.json   (adds/overwrites 'estimated_cost_ms' for every plan and prints it)"""
import json, sys, heapq, os
H = os.path.dirname(os.path.abspath(__file__))
topo = json.load(open(f'{H}/topology_fitiot15.json')); ci = json.load(open(f'{H}/cost_inputs.json'))
typ = {n['id']: n['type'] for n in topo['nodes']}
adj = {}
for l in topo['links']:
    adj.setdefault(l['a'], []).append((l['b'], l['latency_ms'])); adj.setdefault(l['b'], []).append((l['a'], l['latency_ms']))
def dist(s, t):
    if s == t: return 0.0
    d, pq = {s: 0.0}, [(0.0, s)]
    while pq:
        x, u = heapq.heappop(pq)
        if u == t: return x
        for v, w in adj[u]:
            if x + w < d.get(v, 1e18): d[v] = x + w; heapq.heappush(pq, (x + w, v))
up = {}
for a, b in ci['workflow_edges']: up.setdefault(b, []).append(a)
order = ['source', 'redis-source', 'filter', 'map', 'join', 'aggregation', 'sink']
def cost(placement):
    L = {}
    for op in order:
        dev = placement[op]
        L[op] = ci['processing'][typ[dev]][op] + max([L[u] + dist(placement[u], dev) for u in up.get(op, [])] or [0.0])
    return L['sink']
if __name__ == '__main__':
    data = json.load(open(sys.argv[1]))
    for p in data['plans']:
        p['estimated_cost_ms'] = round(cost({op: v['device'] for op, v in p['placement'].items()}), 6)
        print(p['plan_id'], p['estimated_cost_ms'])
    json.dump(data, open(sys.argv[1], 'w'), indent=1)
