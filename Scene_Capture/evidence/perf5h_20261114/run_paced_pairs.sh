#!/bin/bash
set -euo pipefail
base=/home/mylin/Desktop/Eyes/classroom_scan
capture=$base/results/room_20261114_104442_20261114_104913_3bfd9a75
cp "$base/app/perf_20261114_baseline/bench_paced.py" "$base/app/perf_20261114_c4/bench_paced.py"
for version_run in baseline_r1 c4_r1 c4_r2 baseline_r2 baseline_r3 c4_r3; do
    version=${version_run%_r*}
    cd "$base/app/perf_20261114_$version"
    OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_paced.py "$capture" "$base/results/perf5h_paced_v2_$version_run"
done
