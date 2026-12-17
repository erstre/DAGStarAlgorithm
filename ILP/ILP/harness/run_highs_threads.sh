#!/usr/bin/env bash
cd "$(dirname "$0")"
echo "cores on this machine: $(nproc)"
WORKFLOWS="${WORKFLOWS:-train,etl}" SIZES="${SIZES:-1023,2047}" THREADS="${THREADS:-1,2,4,8,16,32}" DAGSTAR=none \
MIGRATION="${MIGRATION:-off,on}" REPEAT="${REPEAT:-1}" TL="${TL:-1200}" bash start_jar.sh
