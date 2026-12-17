"""Estimated cost vs measured latency (step 5 of PROTOCOL.md).
Usage: python3 analyze.py plans.json measurements.csv [out_dir]
measurements.csv columns: plan_id, rate, repetition, median_latency_ms, p95_latency_ms, mean_latency_ms,
                          tuples_at_tracker, expected_tuples, saturated, notes"""
import sys, json, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plans = json.load(open(sys.argv[1]))['plans']; out = sys.argv[3] if len(sys.argv) > 3 else '.'
est = pd.DataFrame([{'plan_id': p['plan_id'], 'group': p['group'], 'estimated_cost_ms': p['estimated_cost_ms']} for p in plans])
m = pd.read_csv(sys.argv[2])
results = {}
fig, ax = plt.subplots(figsize=(3.6, 2.7))
style = {1000: ('#257de0', 'o'), 10000: ('#f47230', 's')}
for rate, mr in m.groupby('rate'):
    g = mr.groupby('plan_id')['median_latency_ms'].agg(['median', 'min', 'max', 'count']).reset_index()
    d = est.merge(g, on='plan_id', how='inner')
    rho = stats.spearmanr(d.estimated_cost_ms, d['median']).statistic
    tau = stats.kendalltau(d.estimated_cost_ms, d['median']).statistic
    d['measured_rank'] = d['median'].rank(method='min').astype(int)
    dag = d[d.group.str.startswith('optimal')].iloc[0]; best = d.loc[d['median'].idxmin()]
    results[int(rate)] = dict(plans=len(d), runs_per_plan=[int(d['count'].min()), int(d['count'].max())],
        spearman=float(rho), kendall=float(tau), saturated_runs=int(mr['saturated'].astype(bool).sum()),
        dagstar_plan=dag.plan_id, dagstar_measured_ms=float(dag['median']), dagstar_measured_rank=int(dag.measured_rank),
        fastest_plan=best.plan_id, fastest_measured_ms=float(best['median']),
        dagstar_gap_to_fastest_pct=float(100 * (dag['median'] - best['median']) / best['median']))
    d.to_csv(f'{out}/per_plan_{int(rate)}.csv', index=False)
    c, mk = style.get(int(rate), ('#00b894', '^'))
    ax.errorbar(d.estimated_cost_ms, d['median'], yerr=[d['median'] - d['min'], d['max'] - d['median']], fmt=mk, color=c,
                ms=5, mec='white', mew=0.6, elinewidth=0.8, capsize=1.5, label=f'{int(rate):,} events/s (ρ = {rho:.2f})')
ax.set_xlabel('Estimated plan cost (ms)'); ax.set_ylabel('Measured latency per tuple (ms)')
ax.grid(True, color='#e6e6e6', lw=0.6); [ax.spines[k].set_visible(False) for k in ['top', 'right']]
ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.savefig(f'{out}/fig_estimated_vs_measured.pdf', bbox_inches='tight'); fig.savefig(f'{out}/fig_estimated_vs_measured.png', dpi=220, bbox_inches='tight')
json.dump(results, open(f'{out}/results.json', 'w'), indent=1)
print(json.dumps(results, indent=1))
