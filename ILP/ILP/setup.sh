#!/usr/bin/env bash
set -euo pipefail
WORK=$(cd "$(dirname "$0")" && pwd); HARN="$WORK/harness"
REPO=$(dirname "$WORK")
JAR="${ILP_JAR:-$WORK/dagstar.jar}"; BASE="${ILP_JAR_BASE:-$WORK/test-files}"
PYTHON="${PYTHON:-python3}"
say() { echo; echo "== $*"; }

say "1/7 DAG* input data"
for f in datasets network_sample yahoo_workflow.json train_workflow.json etl_workflow.json stats_workflow.json; do
  [ -e "$REPO/$f" ] || { echo "ERROR: $REPO/$f not found (the ILP folder must be inside the DAG* repository)"; exit 1; }
done
echo "   $REPO"

say "2/7 Python environment ($($PYTHON --version))"
[ -d "$WORK/venv" ] || $PYTHON -m venv "$WORK/venv" || { echo "ERROR: run  sudo apt install -y python3-venv  and try again"; exit 1; }
. "$WORK/venv/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$WORK/requirements.txt"
python3 -c "import highspy; print('HiGHS', highspy.Highs().version())"

CPLEX_ENV=""
if [ "${SOLVERS:-highs,cplex}" = highs ]; then
  say "3/7 + 4/7 CPLEX skipped (SOLVERS=highs)"
else
  say "3/7 CPLEX Optimization Studio"
  COS="${CPLEX_DIR:-$(ls -d "$HOME"/ibm/ILOG/CPLEX_Studio* /opt/ibm/ILOG/CPLEX_Studio* 2>/dev/null | sort | tail -1 || true)}"
  [ -n "$COS" ] && [ -d "$COS/cplex/bin" ] || { echo "ERROR: CPLEX Optimization Studio not found. Set CPLEX_DIR=/path/to/CPLEX_Studio, or use SOLVERS=highs"; exit 1; }
  BIN=$(ls -d "$COS"/cplex/bin/*/ | head -1); BIN=${BIN%/}
  D=$(basename "$COS" | tr -cd '0-9')
  echo "   folder: $COS"
  BANNER=$("$BIN/cplex" -c quit 2>&1 | grep -i -m1 "welcome" || true)
  echo "   $BANNER"
  if echo "$BANNER" | grep -qi community; then
    echo "ERROR: this is the CPLEX Community edition (at most 1000 variables/constraints)."
    echo "Install the full edition, or run with SOLVERS=highs and add the Community edition with: pip install cplex"
    exit 1
  fi

  say "4/7 Python package cplex $D -> full edition from $COS"
  if [ ${#D} -ge 4 ]; then VER="${D:0:2}.${D:2:1}.${D:3:1}.*"; else VER=""; fi
  pip install -q "cplex${VER:+==$VER}" docplex || pip install -q cplex docplex
  docplex config --upgrade "$COS"
  export "CPLEX_STUDIO_DIR$D=$COS" CPLEX_CPXCHECKLIC_BINDIR="$BIN"
  CPLEX_ENV="export CPLEX_STUDIO_DIR$D=\"$COS\" CPLEX_CPXCHECKLIC_BINDIR=\"$BIN\""
fi

say "5/7 environment file env.sh"
cat > "$WORK/env.sh" <<EOT
. "$WORK/venv/bin/activate"
unset DAGSTAR_WORK DAGSTAR_REPO
export ILP_JAR="$JAR" ILP_JAR_BASE="$BASE"
$CPLEX_ENV
cd "$HARN"
EOT
. "$WORK/env.sh"

say "6/7 checks"
if [ "${SOLVERS:-highs,cplex}" != highs ]; then
  python3 -c "import cplex; c=cplex.Cplex(); c.set_results_stream(None); c.set_log_stream(None); c.variables.add(obj=[1.0]*3000); c.solve(); print('CPLEX', c.get_version(), 'full licence OK')" \
   || { echo "ERROR: CPLEX runs as the Community edition"; exit 1; }
fi
python3 validate_small.py | tail -1

say "7/7 jar experiments (dagstar.jar + test-files)"
if [ -f "$JAR" ] && [ -d "$BASE/net_1023" ]; then
  command -v java >/dev/null || { echo "ERROR: run  sudo apt install -y openjdk-17-jdk-headless  and try again"; exit 1; }
  if command -v javac >/dev/null; then
    javac --release 17 -cp "$JAR" -d "$WORK/jar_bridge/build" "$WORK/jar_bridge/JarBridge.java" 2>/dev/null || \
      javac -cp "$JAR" -d "$WORK/jar_bridge/build" "$WORK/jar_bridge/JarBridge.java"
  fi
  JAVA_XMX="${JAVA_XMX:-4g}" python3 -c "
import jar_instances as J
inst, root = J.load_jar_instance('train', 1023)
print('TRAIN-1023 read with the jar:', len(inst.ops), 'operators,', len(inst.configs[inst.ops[0]]), 'devices each')" 2>&1 | grep -v -E "JAVA_TOOL|_JAVA_OPTIONS"
else
  echo "   dagstar.jar or test-files/net_1023 not found in $WORK: the jar experiments are not available"
fi
echo; echo "SETUP DONE"
