import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK
import json, statistics as st
import pandas as pd

H = WORK + "/harness"
rows = [json.loads(l) for l in open(H + "/results_jar.jsonl")]


def method_of(s):
    base = s[:-4] if s.endswith("-mig") else s
    if base.startswith(("ilp-", "cplex-")):
        sv, form, t = base.split("-")
        return f"ILP pairwise ({'HiGHS' if sv == 'ilp' else 'CPLEX'}, {t[1:]} thr)"
    if base == "dagjar-serial":
        return "DAG* serial (jar)"
    return f"DP-DAG* parallel (jar, {base.rsplit('-t', 1)[1]} thr)"


def order_of(m):
    import re
    t = re.search(r"(\d+) thr", m)
    return (0 if m.startswith("DAG*") else 1 if m.startswith("DP") else 2, "CPLEX" in m, "pair" in m, int(t.group(1)) if t else 0)


def status_of(r):
    res = r.get("result") or {}
    if r["solver"].startswith("dagjar"):
        if res.get("found"):
            return "Optimal"
        if r.get("timeout"):
            return "timeout"
        return "out of memory" if r.get("returncode") == -9 or "OutOfMemoryError" in r.get("err_tail", "") \
            else f"no solution (rc={r.get('returncode')})"
    if res.get("status"):
        return res["status"]
    if "1016" in (r.get("err_tail") or ""):
        return "CPLEX size limit (Community edition)"
    return "timeout" if r.get("timeout") else ("out of memory" if r.get("returncode") == -9 else f"crash (rc={r.get('returncode')})")


groups = {}
for r in rows:
    groups.setdefault((r["instance"], r["solver"]), []).append(r)

out = []
for (inst, solver), rs in groups.items():
    wf, n = inst.split("-")[0], int(inst.split("-")[1])
    ok = [r for r in rs if status_of(r) == "Optimal"]
    r0 = (ok or rs)[-1]
    res = r0.get("result") or {}
    med = lambda f: st.median(f(r) for r in ok) if ok else None
    if solver.startswith("dagjar"):
        d = {"time_ms": med(lambda r: 1000 * r["result"]["search_s"]), "solve_ms": None,
             "objective": res.get("total_cost"), "latency": res.get("real_cost"),
             "migration_cost": res.get("migration_cost"), "iterations": res.get("iterations")}
    else:
        je = r0.get("jar_eval") or {}
        d = {"time_ms": med(lambda r: 1000 * r["result"]["total_s"]), "solve_ms": med(lambda r: 1000 * r["result"]["solve_s"]),
             "objective": res.get("obj"), "latency": res.get("latency"), "migration_cost": res.get("migration"),
             "jar_check_latency": je.get("real_cost"), "jar_check_migration": je.get("migration_cost"),
             "ilp_variables": res.get("n_vars"), "bb_nodes": res.get("bb_nodes")}
    out.append({"workflow": wf, "devices": n, "migration": "on" if solver.endswith("-mig") else "off",
                "method": method_of(solver), "status": status_of(r0), "runs": len(rs), **d,
                "peak_rss_mb": max(r.get("peak_rss_mb") or 0 for r in rs), "search_space": float(rs[0].get("space") or 0)})
df = pd.DataFrame(out)
df["_o"] = df.method.map(order_of)
df = df.sort_values(["devices", "workflow", "migration", "_o"]).drop(columns="_o")
df["migration_cost"] = pd.to_numeric(df["migration_cost"], errors="coerce")
df.loc[df.migration == "off", "migration_cost"] = float("nan")
df.to_csv(H + "/jar_results_ms.csv", index=False)
df.to_csv(H + "/jar_results_ms_excel.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
try:
    df.to_excel(H + "/jar_results_ms.xlsx", index=False)
except Exception as e:
    print("no .xlsx written:", e)

lines, bad = [], 0
for (n, wf, mig), g in df.groupby(["devices", "workflow", "migration"]):
    vals = g[g.status == "Optimal"]["objective"].dropna().tolist()
    if len(vals) > 1 and max(vals) - min(vals) > 1e-6 * max(1.0, abs(max(vals))):
        bad += 1; lines.append(f"DISAGREE {wf}-{n} migration={mig}: {dict(zip(g.method, g.objective))}")
for _, x in df[df.method.str.startswith("ILP") & (df.status == "Optimal")].iterrows():
    if x.get("jar_check_latency") is None or pd.isna(x.get("jar_check_latency")):
        bad += 1; lines.append(f"NO JAR CHECK {x.workflow}-{x.devices} {x.method}")
        continue
    lat_ok = abs(x.jar_check_latency - x.latency) <= 1e-6 * max(1.0, x.latency)
    mig_ok = x.migration == "off" or abs(x.jar_check_migration - x.migration_cost) <= 1e-6 * max(1.0, x.migration_cost)
    if not (lat_ok and mig_ok):
        bad += 1; lines.append(f"JAR CHECK MISMATCH {x.workflow}-{x.devices} mig={x.migration} {x.method}: "
                               f"HiGHS {x.latency}/{x.migration_cost} vs jar {x.jar_check_latency}/{x.jar_check_migration}")
lines.insert(0, f"settings checked: {df.groupby(['devices', 'workflow', 'migration']).ngroups} | problems: {bad}")
open(H + "/jar_check.txt", "w").write("\n".join(lines) + "\n")

pd.set_option("display.width", 250, "display.max_rows", 300)
cols = ["workflow", "devices", "migration", "method", "status", "time_ms", "solve_ms", "objective", "latency",
        "migration_cost", "jar_check_latency", "jar_check_migration"]
print(df[[c for c in cols if c in df]].to_string(index=False, na_rep="",
      float_format=lambda x: f"{x:.6f}" if abs(x) < 100 else f"{x:.1f}"))
print("\n" + "\n".join(lines))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
COL = ["#eb6834", "#52514e", "#2a78d6", "#1baf7a", "#8e5bd0", "#c08a1e"]
methods = sorted(df.method.unique(), key=order_of)
style = {m: (COL[i % len(COL)], "^" if "DAG" in m else "s", "DAG" not in m or "serial" in m)
         for i, m in enumerate(methods)}
settings = sorted({(x.devices, x.workflow) for x in df.itertuples()})
CEIL = 3.0e6
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
for ax, mig in zip(axes, ["off", "on"]):
    for i, (n, wf) in enumerate(settings):
        for j, m in enumerate(methods):
            g = df[(df.devices == n) & (df.workflow == wf) & (df.migration == mig) & (df.method == m)]
            if g.empty:
                continue
            x = g.iloc[0]; off = (j - (len(methods) - 1) / 2) * 0.13
            col, mk, filled = style[m]
            if x.status == "Optimal":
                ax.plot(i + off, max(x.time_ms, 1.0), marker=mk, ms=7, color=col, mfc=col if filled else "white", mew=1.6, ls="none", zorder=3)
            else:
                ax.plot(i + off, CEIL, marker="x", ms=7, color=col, mew=2, ls="none", zorder=3)
                ax.annotate({"timeout": "TL", "out of memory": "OOM"}.get(x.status, "F"), (i + off, CEIL),
                            textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#52514e")
    ax.set_yscale("log"); ax.set_ylim(0.5, 4e7)
    ax.axhline(CEIL / 1.6, color="#c3c2b7", lw=0.8, ls="--", zorder=1)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([f"{wf} {n}" for n, wf in settings], rotation=45, ha="right", fontsize=8)
    ax.set_title("without migration" if mig == "off" else "migration-aware (hard-coded root plan)", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e5e0", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("optimisation time (ms, log)", fontsize=9)
handles = [Line2D([], [], marker=style[m][1], color=style[m][0], mfc=style[m][0] if style[m][2] else "white",
                  mew=1.6, ls="none", ms=7, label=m) for m in methods]
handles.append(Line2D([], [], marker="x", color="#52514e", ls="none", mew=2, ms=7, label="failed: TL = time limit, OOM = out of memory"))
fig.legend(handles=handles, loc="upper center", ncol=min(4, len(handles)), fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.savefig(H + "/dagstar_vs_highs_jar_ms.png", dpi=170, bbox_inches="tight")
print(f"\n-> {H}/jar_results_ms.csv, {H}/jar_check.txt, {H}/dagstar_vs_highs_jar_ms.png")
