#!/usr/bin/env bash
# 仅使用固定视频和当前感知目录，监控进程随本轮结束而退出。
set -u
cd /home/mylin/Desktop/Eyes/perception_v1 || exit 1
result="results/nx_v1_trace_20261110/fast_clone_10min_final_01"
logs="logs/nx_v1_trace_20261110/fast_clone_10min_final_01"
if [ -e "$result" ] || [ -e "$logs" ]; then
  echo "本轮结果或日志已存在，拒绝覆盖" >&2
  exit 1
fi
mkdir -p "$logs"
nvpmodel -q > "$logs/power_before.txt" 2>&1
free -h > "$logs/memory_before.txt"
df -h . > "$logs/disk_before.txt"
tegrastats --interval 1000 --logfile "$logs/tegrastats.log" > "$logs/tegrastats.stdout" 2> "$logs/tegrastats.stderr" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
export PIP_CACHE_DIR="$PWD/.cache/pip"
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics"
export TORCH_HOME="$PWD/.cache/torch"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export HF_HOME="$PWD/.cache/huggingface"
export YOLO_OFFLINE=true
.venv/bin/python app/nx_perception_v1/measure_file_10min.py \
  --out "$result" --duration-s 600 --sample-hz 15 \
  --compact-fp32 --threaded-latest --mixed-fp16-backbone --fast-snapshot-clone > "$logs/runner.stdout" 2> "$logs/runner.stderr"
status=$?
nvpmodel -q > "$logs/power_after.txt" 2>&1
free -h > "$logs/memory_after.txt"
exit "$status"
