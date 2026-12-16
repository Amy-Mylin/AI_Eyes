#!/bin/sh
# 只启动待机服务。打开页面不会启动录音、相机或云端请求。
set -eu
root=/home/mylin/Desktop/A_Eyes_Online
systemctl --user start a-eyes-online-realtime.service
i=0
until curl --noproxy '*' --max-time 1 -fsS http://127.0.0.1:18779/api/status >/dev/null; do
    i=$((i+1)); [ "$i" -lt 35 ] || { echo '联网版待机页未启动'; exit 1; }; sleep .15
done
if [ "${1:-}" = '--server' ]; then exit 0; fi
exec /usr/bin/python3 -B "$root/box_window.py"
