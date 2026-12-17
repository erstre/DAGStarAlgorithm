# DAG* vs. exact ILP

This folder compares DAG* with an exact integer linear program (ILP) solved with HiGHS and CPLEX on the
settings of Table 1 (RIoTBench), Table 2 (Yahoo streaming benchmark) and Table 4 (1,023 / 2,047 devices).

The ILP uses the pairwise formulation. Each operator has a binary variable per configuration, and each workflow
edge has a continuous variable per pair of devices; transportation constraints link the two. The objective is
the DAG* cost, R[v] = proc(v) + AGG over predecessors p of (R[p] + latency(p, v)) with AGG = max or sum. In the
migration-aware setting, the objective adds the migration distance from a previous placement.

## Layout

    setup.sh            creates the environment and checks the ILP against exhaustive enumeration
    requirements.txt    Python packages
    harness/ilp.py      ILP model (HiGHS and CPLEX back ends)
    harness/instances.py  reads the DAG* datasets and networks of this repository
    harness/run_*.py    experiments, one per table
    harness/report_*.py result tables (CSV and Excel)
    jar_bridge/         reads the Table 4 instances through dagstar.jar

The input data (`datasets/`, `network_sample/` and the `*_workflow.json` files) are read from the repository
root.

## Requirements

Linux or Windows with WSL (Ubuntu), Python 3.10+.

    sudo apt install -y python3-venv python3-pip

## Setup

    cd ILP
    SOLVERS=highs bash setup.sh
    source env.sh
    pip install cplex docplex

`setup.sh` creates `venv/` and `env.sh` and ends with `ALL MATCH` when the ILP finds the same optimum as
exhaustive enumeration on small instances. `pip install cplex` installs the CPLEX Community edition, which solves
models of at most 1000 variables and constraints. With a full CPLEX Optimization Studio installation (found in
`~/ibm/ILOG` or `/opt/ibm/ILOG`, or set `CPLEX_DIR`) run `bash setup.sh` without `SOLVERS=highs` and skip the
pip step.

## Experiments

Run `source env.sh` in every new terminal. The prompt then starts with `(venv)` and the working directory is
`harness/`.

Table 1, TRAIN / ETL / STATS / PRED on 7, 15 and 31 devices, aggregation max and sum:

    python3 run_riot.py
    python3 report_riot.py

Table 2, YAHOO on 7, 15, 31, 127 and 196 devices, without migration and migration-aware:

    python3 run_yahoo.py
    python3 report_yahoo.py

Table 4, TRAIN / ETL / STATS / PRED on 1,023 and 2,047 devices. This needs `dagstar.jar` and its `test-files/`
folder in `ILP/` (or `ILP_JAR` and `ILP_JAR_BASE`) and a JDK 17+; run `setup.sh` again after adding them.

    bash start_jar.sh
    python3 report_jar.py

`run_highs_threads.sh` runs HiGHS on TRAIN and ETL for 1, 2, 4, 8, 16 and 32 threads.

Options are environment variables written before the command:

| Variable    | Meaning                                         | Default                         |
|-------------|-------------------------------------------------|---------------------------------|
| `SOLVERS`   | `highs`, `cplex` or both                        | `highs,cplex` (Table 4: `highs`) |
| `WORKFLOWS` | subset of `train,etl,stats,pred` (Tables 1, 4)  | all                             |
| `SIZES`     | numbers of devices                              | as in the table                 |
| `AGGR`      | `max`, `sum` or both (Table 1)                  | `max,sum`                       |
| `MIGRATION` | `off`, `on` or both (Tables 2, 4)               | `off,on`                        |
| `THREADS`   | solver threads (Table 4: a list)                | solver default (Table 4: `1,2`) |
| `TL`        | time limit per run, seconds                     | `1200`                          |
| `REPEAT`    | runs per setting; reports use the median        | `1`                             |

Example: `SOLVERS=highs SIZES=7,15 AGGR=max python3 run_riot.py`.

Finished runs are skipped when a script is started again. To start from scratch, delete
`harness/results_riot.jsonl`, `results_yahoo.jsonl` or `results_jar.jsonl`.

## Output

The reports write `riot_results_ms`, `yahoo_results_ms` and `jar_results_ms` in `harness/`, each as `.csv`,
`.xlsx` and `_excel.csv` (semicolon separated, decimal comma). Times are in milliseconds: `time_ms` is model
construction plus solve, `solve_ms` is the solver alone. A report ends with `problems: 0` when all methods reach
the same optimum. Models above the Community edition limit are reported as `CPLEX size limit (Community edition)`.
