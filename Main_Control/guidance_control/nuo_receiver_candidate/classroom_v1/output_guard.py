"""唯一输出的独立关停守护：旧流卡在PortAudio关闭时按原进程身份限时退出。"""

import argparse
import json
import os
from pathlib import Path
import signal
import time


def process_identity(pid):
    stat = Path(f'/proc/{pid}/stat').read_text()
    # comm 可能含空格，先从最后一个右括号之后取字段；starttime为第22项。
    after = stat.rsplit(')', 1)[1].strip().split()
    starttime = after[19]
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    return starttime, command


def shutdown_status(ready, instance):
    try:
        value = json.loads(Path(ready).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if value.get('instance_id') != instance:
        return None
    return value.get('status') if value.get('status') in {'route_lost', 'stopping', 'error'} else None


def should_kill(*, current_starttime, expected_starttime, command, status, elapsed_s, grace_s):
    return (current_starttime == expected_starttime and 'serve_live_output.py' in command
            and status in {'route_lost', 'stopping', 'error'} and elapsed_s >= grace_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--starttime', required=True)
    parser.add_argument('--ready', type=Path, required=True)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--grace-ms', type=int, default=750)
    parser.add_argument('--stderr-log', type=Path, required=True)
    parser.add_argument('--max-stderr-bytes', type=int, default=2_000_000)
    args = parser.parse_args()
    if args.pid <= 1 or not 100 <= args.grace_ms <= 2000 or not 100_000 <= args.max_stderr_bytes <= 10_000_000:
        parser.error('pid或grace范围无效')
    entered = None
    while True:
        try:
            starttime, command = process_identity(args.pid)
        except OSError:
            return
        if starttime != args.starttime or 'serve_live_output.py' not in command:
            return
        try:
            log_too_large = args.stderr_log.stat().st_size >= args.max_stderr_bytes
        except OSError:
            log_too_large = False
        if log_too_large:
            try:
                ready = json.loads(args.ready.read_text(encoding='utf-8'))
                if ready.get('instance_id') == args.instance:
                    ready.update(status='error', contractListening=False,
                                 routeVerified=False, reason='PortAudio stderr超限，守护进程停机')
                    temporary = args.ready.with_name(args.ready.name + '.guard.tmp')
                    temporary.write_text(json.dumps(ready, ensure_ascii=False, indent=2), encoding='utf-8')
                    temporary.replace(args.ready)
            except (OSError, ValueError):
                pass
            record = {'pid': args.pid, 'instance_id': args.instance,
                      'status': 'stderr_limit', 'guardAction': 'SIGKILL_same_process_identity',
                      'monoMs': time.monotonic_ns() // 1_000_000,
                      'stderrBytes': args.stderr_log.stat().st_size}
            args.ready.with_name('guard_stop.json').write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                os.kill(args.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        status = shutdown_status(args.ready, args.instance)
        if status is None:
            entered = None
        elif entered is None:
            entered = time.monotonic()
        if (entered is not None and should_kill(current_starttime=starttime,
                expected_starttime=args.starttime, command=command, status=status,
                elapsed_s=time.monotonic() - entered, grace_s=args.grace_ms / 1000)):
            record = {'pid': args.pid, 'instance_id': args.instance,
                      'status': status, 'guardAction': 'SIGKILL_same_process_identity',
                      'monoMs': time.monotonic_ns() // 1_000_000}
            path = args.ready.with_name('guard_stop.json')
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                os.kill(args.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        time.sleep(.1)


if __name__ == '__main__':
    main()
