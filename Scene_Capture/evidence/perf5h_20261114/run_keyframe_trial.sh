#!/bin/bash
set -euo pipefail
base=/home/mylin/Desktop/Eyes/classroom_scan
while [ ! -f "$base/results/perf5h_final_front_c5_r2/summary.json" ]; do sleep 5; done
cd "$base/app/perf_20261114_c5"
OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_keyframe_selection.py
OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_elapsed_recovery.py
