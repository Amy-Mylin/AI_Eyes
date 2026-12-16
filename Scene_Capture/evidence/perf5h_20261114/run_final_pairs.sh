#!/bin/bash
set -euo pipefail
base=/home/mylin/Desktop/Eyes/classroom_scan
capture=$base/results/room_20261114_104442_20261114_104913_3bfd9a75
while [ ! -f "$base/results/perf5h_paced_v2_c4_r3/paced-result.json" ]; do sleep 5; done
cd "$base/app/perf_20261114_c5"
OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_surface.py "$capture" "$base/app/perf_20261114_baseline/box_persistent_surface.py" "$base/results/perf5h_surface_box.json"
for version_run in c5_r1 baseline_r4 baseline_r5 c5_r2 c5_r3 baseline_r6; do
    version=${version_run%_r*}
    cd "$base/app/perf_20261114_$version"
    OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_paced.py "$capture" "$base/results/perf5h_final_paced_$version_run"
done
for version_run in c5_r1 baseline_r3 c5_r2; do
    version=${version_run%_r*}
    cd "$base/app/perf_20261114_$version"
    OPENBLAS_NUM_THREADS=1 taskset -c 4-7 python3 bench_tracker.py "$capture" "$base/results/perf5h_final_front_$version_run"
done
