# SECBench YAHOO placement benchmark

This repository contains the Java workload, matrix runner, deployment helpers, cost model, and latency analysis. The 28 placements have three scheduled repetitions each. P01 is DAG*. B1, B2, and B3 are Governor, SpringRelax and APEROL e-gsp respectively. Each placement runs the same Java operators.

## Prerequisites

Use Python 3, Java 21, Linux traffic control, Docker, and a working Containernet installation. The deployment needs privileges to create network namespaces and configure links. Python dependencies include docker, PyYAML, NumPy, pandas, SciPy and matplotlib.

The runner expects the image `yahoo-secbench:local`. Install the patched SECBench binaries at `/usr/local/bin/datagen` and `/usr/local/bin/rtracker` with their runtime dependencies. Compile `src/YahooWorker.java` and install the generated class files under `/usr/local/share/yahoo` in the same image. Use upstream SECBench revision `6f57a9b6a230367bb558fb62f02bbe8078721797` and apply `src/microseconds.patch` before building the native binaries. The image needs a shell, Java, and standard Linux network utilities.

Upstream source: https://github.com/nebulastream/secbench

## Running a matrix

Set the shell variable `RATE` to the desired positive integer input rate in events per second. From the repository root:

```bash
: "${RATE:?Set RATE to the desired input rate}"
sed "s/@RATE@/$RATE/g" config/schedule.csv.in > config/schedule.csv
python3 kit/make_ysb_csv.py events.body.csv
{ echo 'user_id,page_id,ad_id,ad_type,event_type,ip_address'; cat events.body.csv; } > events.csv
python3 src/run_matrix.py --root config --data events.csv --out runs \
    --secbench deployment --resource-tracker deployment/resource-tracker.py \
    --warm 30 --measured 120 --copy-evidence captures
mkdir -p analysis
python3 kit/analyze.py config/plans.json runs/measurements.csv analysis
```

Use a dedicated output directory per campaign. Reusing an output directory resumes its ledger. Each run archive contains the diagnostics and tuple records that the runner captured. Use the tracker count to assess delivery for completed windows. The analyzer counts blank saturation flags on failed rows as true.

The deployment uses device assignments from the plans. Optimizer framework labels are retained as metadata. To regenerate the three baseline placements, see `src/rebuild_baselines.py --help` and use the pinned APEROL checkout specified in that file.

Upstream optimizer: https://github.com/DBanelas/aperol
