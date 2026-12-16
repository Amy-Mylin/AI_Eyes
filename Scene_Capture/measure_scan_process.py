"""在Linux盒端记录指定扫描进程的资源，保留命令、日志和退出状态。"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
samples = []


def environment():
    temperatures={}
    for path in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:temperatures[path.parent.name]=int(path.read_text())/1000
        except OSError:pass
    return dict(loadavg=os.getloadavg(),temperatures_c=temperatures)


before=environment()


def process_tree_rss(pid):
    # 部分Jetson内核没有/proc/PID/task/PID/children，按PPID建立进程树。
    snapshot = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            text = path.read_text()
            fields = text[text.rfind(')')+2:].split()
            snapshot[int(path.parent.name)] = (int(fields[1]), int(fields[21]))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    pending = [pid]
    total = 0
    while pending:
        current = pending.pop()
        parent, pages = snapshot.get(current, (0, 0))
        total += pages
        pending.extend(child for child,(parent,_) in snapshot.items() if parent==current)
    return total * os.sysconf('SC_PAGE_SIZE') // 1024


with args.output.with_suffix('.log').open('w') as log:
    process = subprocess.Popen(args.command, stdout=log, stderr=subprocess.STDOUT)
    while process.poll() is None:
        status = Path(f'/proc/{process.pid}/status')
        try:
            fields = dict(line.split(':', 1) for line in status.read_text().splitlines() if ':' in line)
            samples.append({
                'seconds': time.monotonic() - started,
                'rss_kib': int(fields.get('VmRSS', '0 kB').split()[0]),
                'high_water_kib': int(fields.get('VmHWM', '0 kB').split()[0]),
                'tree_rss_kib': process_tree_rss(process.pid),
            })
        except FileNotFoundError:
            pass
        time.sleep(.2)
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
result = dict(command=args.command, exit_code=process.returncode,
              seconds=time.monotonic()-started, peak_rss_kib=usage.ru_maxrss,
              sampled_peak_tree_rss_kib=max((sample['tree_rss_kib'] for sample in samples), default=0),
              cpu_user_s=usage.ru_utime, cpu_system_s=usage.ru_stime, samples=samples,
              environment_before=before,environment_after=environment())
args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps({key:value for key,value in result.items() if key!='samples'}, ensure_ascii=False), flush=True)
raise SystemExit(process.returncode)
