import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, statistics as st
import pandas as pd

H = WORK + "/harness"
rows = [json.loads(l) for l in open(H + "/results_riot.jsonl")]


def status_of(r):
    res = r.get("result") or {}
    if res.get("status"):
        return res["status"]
    if "1016" in (r.get("err_tail") or ""):
        return "CPLEX size limit (Community edition)"
    if r.get("timeout"):
        return "timeout"
    return "out of memory" if r.get("returncode") == -9 else f"crash (rc={r.get('returncode')})"


groups = {}
for r in rows:
    groups.setdefault((r["instance"], r["solver"]), []).append(r)
out = []
for (inst, key), rs in groups.items():
    wf, n, ag = inst.split("-")
    ok = [r for r in rs if status_of(r) == "Optimal"]
    r0 = (ok or rs)[-1]
    res = r0.get("result") or {}
    sv, form = key.split("-")
    med = lambda f: st.median(f(r["result"]) for r in ok) if ok else None
    out.append({"workflow": wf, "devices": int(n), "aggr": ag,
                "method": "ILP pairwise" + (" (HiGHS)" if sv == "ilp" else " (CPLEX)"),
                "status": status_of(r0), "runs": len(rs), "time_ms": med(lambda x: 1000 * x["total_s"]),
                "solve_ms": med(lambda x: 1000 * x["solve_s"]), "objective": res.get("obj"), "plan_cost": res.get("eval"),
                "ilp_variables": res.get("n_vars"), "ilp_rows": res.get("n_rows"),
                "bb_nodes": res.get("bb_nodes"), "peak_rss_mb": max(r.get("peak_rss_mb") or 0 for r in rs),
                "_o": (int(n), ["TRAIN", "PRED", "STATS", "ETL"].index(wf) if wf in ("TRAIN", "PRED", "STATS", "ETL") else 9,
                       ag, sv == "cplex", form)})
df = pd.DataFrame(out).sort_values("_o").drop(columns="_o")
df["ilp_variables"] = df["ilp_variables"].astype("Int64")
df.to_csv(H + "/riot_results_ms.csv", index=False)
df.to_csv(H + "/riot_results_ms_excel.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
try:
    df.to_excel(H + "/riot_results_ms.xlsx", index=False)
except Exception as e:
    print("no .xlsx written:", e)

bad = []
for (wf, n, ag), g in df.groupby(["workflow", "devices", "aggr"]):
    v = g[g.status == "Optimal"].objective.dropna().tolist() + g[g.status == "Optimal"].plan_cost.dropna().tolist()
    allv = v
    if len(allv) > 1 and max(allv) - min(allv) > 1e-6 * max(1.0, abs(max(allv))):
        bad.append(f"DISAGREE {wf}-{n}-{ag}: {dict(zip(g.method, g.objective))}")
pd.set_option("display.width", 250, "display.max_rows", 300)
print(df[["workflow", "devices", "aggr", "method", "status", "time_ms", "solve_ms", "objective",
          "ilp_variables"]].to_string(index=False, na_rep="", float_format=lambda x: f"{x:.6f}" if abs(x) < 100 else f"{x:.1f}"))
print(f"\nsettings checked: {df.groupby(['workflow', 'devices', 'aggr']).ngroups} | problems: {len(bad)}")
for b in bad:
    print(b)
print(f"-> {H}/riot_results_ms.xlsx (also .csv and _excel.csv)")
