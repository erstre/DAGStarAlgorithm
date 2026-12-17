import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, statistics as st
import pandas as pd
from instances import load_ysb_py, YSB_PREV_BY_N

H = WORK + "/harness"
rows = [json.loads(l) for l in open(H + "/results_yahoo.jsonl")]
insts = {}


def method_of(key):
    k = key[:-4] if key.endswith("-mig") else key
    sv, form = k.split("-")
    return "ILP pairwise" + (" (HiGHS)" if sv == "ilp" else " (CPLEX)")


groups = {}
for r in rows:
    groups.setdefault((r["instance"], r["solver"]), []).append(r)
out = []
for (inst, key), rs in groups.items():
    n = int(inst.split("-")[1])
    mig = key.endswith("-mig")
    ok = [r for r in rs if (r.get("result") or {}).get("status") == "Optimal"]
    r0 = (ok or rs)[-1]
    res = r0.get("result") or {}
    status = res.get("status") or ("timeout" if r0.get("timeout") else
              "CPLEX size limit (Community edition)" if "1016" in (r0.get("err_tail") or "") else
              f"crash (rc={r0.get('returncode')})")
    lat = migc = None
    plan = res.get("plan")
    if plan:
        I = insts.setdefault(n, load_ysb_py(n))
        a = {v: next(i for i, c in enumerate(I.configs[v]) if c[0] == plan[v][0] and c[1] == plan[v][1]) for v in I.ops}
        lat = I.evaluate(a)
        if mig:
            migc = max(I.raw_dist(I.configs[v][a[v]][0], YSB_PREV_BY_N[n][v]) for v in I.ops)
    med = lambda f: st.median(f((r.get("result") or {})) for r in ok) if ok else None
    out.append({"devices": n, "setting": "migration-aware" if mig else "no migration", "method": method_of(key),
                "status": status, "runs": len(rs), "time_ms": med(lambda x: 1000 * x["total_s"]),
                "solve_ms": med(lambda x: 1000 * x["solve_s"]) if "solve_s" in res else None,
                "objective": res.get("obj"), "latency": lat, "migration": migc, "ilp_variables": res.get("n_vars"),
                "peak_rss_mb": max(r.get("peak_rss_mb") or 0 for r in rs),
                "plan": "; ".join(f"{v}->{d}/{f}" for v, (d, f) in plan.items()) if plan else "",
                "_o": (n, mig, key.startswith("cplex"), "pair" in key)})
df = pd.DataFrame(out).sort_values("_o").drop(columns="_o")
df.to_csv(H + "/yahoo_results_ms.csv", index=False)
df.to_csv(H + "/yahoo_results_ms_excel.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
try:
    df.to_excel(H + "/yahoo_results_ms.xlsx", index=False)
except Exception as e:
    print("no .xlsx written:", e)

bad = []
for (n, s), g in df.groupby(["devices", "setting"]):
    v = g[g.status == "Optimal"].objective.dropna().tolist()
    if len(v) > 1 and max(v) - min(v) > 1e-6 * max(1.0, abs(max(v))):
        bad.append(f"DISAGREE YAHOO-{n} {s}: {dict(zip(g.method, g.objective))}")
pd.set_option("display.width", 250, "display.max_rows", 200)
print(df.drop(columns=["plan", "ilp_variables", "peak_rss_mb", "runs"]).to_string(
    index=False, na_rep="", float_format=lambda x: f"{x:.6f}" if abs(x) < 100 else f"{x:.1f}"))
print(f"\nsettings checked: {df.groupby(['devices', 'setting']).ngroups} | problems: {len(bad)}")
for b in bad:
    print(b)
print(f"-> {H}/yahoo_results_ms.xlsx (also .csv and _excel.csv)")
