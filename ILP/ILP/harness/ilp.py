import time, math
import numpy as np
import highspy


class Model:
    def __init__(self):
        self.cost, self.lb, self.ub, self.integ = [], [], [], []
        self.rows_idx, self.rows_val, self.rlo, self.rup = [], [], [], []

    def var(self, cost=0.0, lb=0.0, ub=math.inf, integer=False):
        self.cost.append(cost); self.lb.append(lb); self.ub.append(ub); self.integ.append(1 if integer else 0)
        return len(self.cost) - 1

    def row(self, terms, lo, up):
        idx = [k for k, v in terms.items() if v != 0.0]
        self.rows_idx.append(idx)
        self.rows_val.append([terms[k] for k in idx])
        self.rlo.append(lo); self.rup.append(up)

    def to_highs(self):
        lp = highspy.HighsLp()
        lp.num_col_ = len(self.cost)
        lp.num_row_ = len(self.rlo)
        lp.col_cost_ = np.array(self.cost, dtype=float)
        lp.col_lower_ = np.array(self.lb, dtype=float)
        lp.col_upper_ = np.array([u if u != math.inf else highspy.kHighsInf for u in self.ub], dtype=float)
        lp.row_lower_ = np.array([l if l != -math.inf else -highspy.kHighsInf for l in self.rlo], dtype=float)
        lp.row_upper_ = np.array([u if u != math.inf else highspy.kHighsInf for u in self.rup], dtype=float)
        starts = np.zeros(len(self.rlo) + 1, dtype=np.int32)
        starts[1:] = np.cumsum([len(i) for i in self.rows_idx])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = starts
        lp.a_matrix_.index_ = np.array([j for r in self.rows_idx for j in r], dtype=np.int32)
        lp.a_matrix_.value_ = np.array([v for r in self.rows_val for v in r], dtype=float)
        lp.integrality_ = [highspy.HighsVarType.kInteger if t else highspy.HighsVarType.kContinuous for t in self.integ]
        return lp


def _add(d, k, v):
    d[k] = d.get(k, 0.0) + v


def build(inst, form="pair", mig_prev=None, theta=None):
    M = Model()
    ops = inst.ops
    X = {}
    devconf = {}
    for v in ops:
        devconf[v] = {}
        for ci, (dev, _, _) in enumerate(inst.configs[v]):
            devconf[v].setdefault(dev, []).append(ci)
        if len(inst.configs[v]) > 1:
            for ci in range(len(inst.configs[v])):
                X[(v, ci)] = M.var(0.0, 0.0, 1.0, True)
            M.row({X[(v, ci)]: 1.0 for ci in range(len(inst.configs[v]))}, 1.0, 1.0)

    def proc_expr(v):
        cfg = inst.configs[v]
        if len(cfg) == 1:
            return {}, cfg[0][2]
        return {X[(v, ci)]: c for ci, (_, _, c) in enumerate(cfg)}, 0.0

    def devshare(v, dev):
        cis = devconf[v].get(dev, [])
        if len(inst.configs[v]) == 1:
            return {}, (1.0 if cis else 0.0)
        return {X[(v, ci)]: 1.0 for ci in cis}, 0.0

    if form != "pair":
        raise ValueError(f"unknown formulation {form}")
    def comm(p, v):
        dp, dv = list(devconf[p]), list(devconf[v])
        if len(dp) == 1 or len(dv) == 1:
            terms, const = {}, 0.0
            if len(dp) == 1 and len(dv) == 1:
                return {}, inst.dist(dp[0], dv[0])
            fixed, other, ow = (dp[0], v, dv) if len(dp) == 1 else (dv[0], p, dp)
            for b in ow:
                t, c = devshare(other, b)
                for k, val in t.items():
                    _add(terms, k, inst.dist(fixed, b) * val)
                const += inst.dist(fixed, b) * c
            return terms, const
        Y = {}
        terms, const = {}, 0.0
        for a in dp:
            for b in dv:
                y = M.var(0.0, 0.0, 1.0)
                Y[(a, b)] = y
                dd = inst.dist(a, b)
                if dd:
                    terms[y] = dd
        for a in dp:
            t, c = devshare(p, a)
            r = {Y[(a, b)]: 1.0 for b in dv}
            for k, val in t.items():
                _add(r, k, -val)
            M.row(r, c, c)
        for b in dv:
            t, c = devshare(v, b)
            r = {Y[(a, b)]: 1.0 for a in dp}
            for k, val in t.items():
                _add(r, k, -val)
            M.row(r, c, c)
        return terms, const

    R = {v: M.var(0.0, 0.0, math.inf) for v in ops}
    for v in inst.topo():
        pt, pc = proc_expr(v)
        if not inst.preds[v]:
            t = {R[v]: 1.0}
            for k, val in pt.items():
                _add(t, k, -val)
            M.row(t, pc, math.inf)
            continue
        if inst.aggr == "max":
            for p in inst.preds[v]:
                ct, cc = comm(p, v)
                t = {R[v]: 1.0, R[p]: -1.0}
                for k, val in pt.items(): _add(t, k, -val)
                for k, val in ct.items(): _add(t, k, -val)
                M.row(t, pc + cc, math.inf)
        else:
            t = {R[v]: 1.0}
            const = pc
            for k, val in pt.items(): _add(t, k, -val)
            for p in inst.preds[v]:
                ct, cc = comm(p, v)
                _add(t, R[p], -1.0)
                for k, val in ct.items(): _add(t, k, -val)
                const += cc
            M.row(t, const, math.inf)
    END = M.var(1.0, 0.0, math.inf)
    if inst.aggr == "max":
        for s in inst.sinks:
            M.row({END: 1.0, R[s]: -1.0}, 0.0, math.inf)
    else:
        t = {END: 1.0}
        for s in inst.sinks: _add(t, R[s], -1.0)
        M.row(t, 0.0, math.inf)
    MIG = None
    if mig_prev is not None:
        MIG = M.var(1.0, 0.0, math.inf)
        for v in ops:
            t, const = {MIG: 1.0}, 0.0
            for ci, (dev, _, _) in enumerate(inst.configs[v]):
                dd = inst.raw_dist(dev, mig_prev[v])
                if len(inst.configs[v]) == 1:
                    const += dd
                elif dd:
                    t[X[(v, ci)]] = -dd
            M.row(t, const, math.inf)
    if theta is not None:
        t = {END: 1.0}
        if MIG is not None: t[MIG] = 1.0
        M.row(t, -math.inf, theta)
    return M, X


def solve(inst, form="pair", time_limit=1800.0, threads=None, mig_prev=None, theta=None, verbose=False):
    t0 = time.perf_counter()
    M, X = build(inst, form, mig_prev, theta)
    lp = M.to_highs()
    t1 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", verbose)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-9)
    h.setOptionValue("time_limit", float(time_limit))
    if threads:
        h.setOptionValue("threads", int(threads))
    h.passModel(lp)
    h.run()
    t2 = time.perf_counter()
    status = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    res = {"form": form, "status": status, "build_s": t1 - t0, "solve_s": t2 - t1, "total_s": t2 - t0,
           "n_vars": len(M.cost), "n_int": int(sum(M.integ)), "n_rows": len(M.rlo),
           "nnz": int(sum(len(r) for r in M.rows_idx)), "bb_nodes": int(info.mip_node_count),
           "obj": None, "gap": float(info.mip_gap) if info.mip_gap is not None else None, "assign": None}
    if status in ("Optimal", "Time limit reached") and info.primal_solution_status == 2:
        sol = h.getSolution().col_value
        assign = {}
        for v in inst.ops:
            if len(inst.configs[v]) == 1:
                assign[v] = 0
            else:
                assign[v] = int(np.argmax([sol[X[(v, ci)]] for ci in range(len(inst.configs[v]))]))
        res["assign"] = assign
        res["obj"] = float(info.objective_function_value)
    return res


def solve_cplex(inst, form="pair", time_limit=1800.0, threads=None, mig_prev=None, theta=None, verbose=False):
    import cplex
    t0 = time.perf_counter()
    M, X = build(inst, form, mig_prev, theta)
    n, m = len(M.cost), len(M.rlo)
    c = cplex.Cplex()
    if not verbose:
        c.set_log_stream(None); c.set_results_stream(None); c.set_warning_stream(None); c.set_error_stream(None)
    c.objective.set_sense(c.objective.sense.minimize)
    types = ["B" if t and M.lb[i] == 0.0 and M.ub[i] == 1.0 else ("I" if t else "C") for i, t in enumerate(M.integ)]
    c.variables.add(obj=list(map(float, M.cost)), lb=list(map(float, M.lb)),
                    ub=[u if u != math.inf else cplex.infinity for u in M.ub], types="".join(types))
    senses, rhs, ranges, lin = [], [], [], []
    for idx, val, lo, up in zip(M.rows_idx, M.rows_val, M.rlo, M.rup):
        lin.append(cplex.SparsePair(ind=list(map(int, idx)), val=list(map(float, val))))
        if lo == up:
            senses.append("E"); rhs.append(lo); ranges.append(0.0)
        elif math.isfinite(lo) and math.isfinite(up):
            senses.append("R"); rhs.append(lo); ranges.append(up - lo)
        elif math.isfinite(lo):
            senses.append("G"); rhs.append(lo); ranges.append(0.0)
        else:
            senses.append("L"); rhs.append(up); ranges.append(0.0)
    c.linear_constraints.add(lin_expr=lin, senses="".join(senses), rhs=rhs, range_values=ranges)
    c.parameters.mip.tolerances.mipgap.set(0.0)
    c.parameters.mip.tolerances.absmipgap.set(1e-9)
    c.parameters.timelimit.set(float(time_limit))
    if threads:
        c.parameters.threads.set(int(threads))
    t1 = time.perf_counter()
    c.solve()
    t2 = time.perf_counter()
    st = c.solution.get_status()
    S = c.solution.status
    status = {S.MIP_optimal: "Optimal", S.optimal_tolerance: "Optimal", S.MIP_infeasible: "Infeasible",
              S.MIP_time_limit_feasible: "Time limit reached", S.MIP_time_limit_infeasible: "Time limit reached",
              S.MIP_infeasible_or_unbounded: "Infeasible"}.get(st, f"status {st}")
    res = {"form": "cplex-" + form, "status": status, "build_s": t1 - t0, "solve_s": t2 - t1, "total_s": t2 - t0,
           "n_vars": n, "n_int": int(sum(M.integ)), "n_rows": m, "nnz": int(sum(len(r) for r in M.rows_idx)),
           "bb_nodes": None, "obj": None, "gap": None, "assign": None, "cplex_version": c.get_version()}
    try:
        res["bb_nodes"] = int(c.solution.progress.get_num_nodes_processed())
    except Exception:
        pass
    if status in ("Optimal", "Time limit reached") and c.solution.is_primal_feasible():
        sol = c.solution.get_values()
        res["assign"] = {v: (0 if len(inst.configs[v]) == 1 else
                             int(np.argmax([sol[X[(v, ci)]] for ci in range(len(inst.configs[v]))]))) for v in inst.ops}
        res["obj"] = float(c.solution.get_objective_value())
        res["gap"] = float(c.solution.MIP.get_mip_relative_gap())
    return res
