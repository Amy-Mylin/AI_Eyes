"""独立执行电脑对齐；CPU亲和限制只在本进程内存活，不传给后续Brush训练。"""
import argparse,json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('capture',type=Path);parser.add_argument('output',type=Path)
parser.add_argument('--cache-dir',type=Path,required=True)
parser.add_argument('--performance-cores',action='store_true')
args=parser.parse_args()
policy=dict(applied=False,reason='default_scheduling')
if args.performance_cores:
    try:
        from pc_cpu_policy import prefer_performance_cores
    except ImportError as error:
        policy=dict(applied=False,reason='policy_module_unavailable',error=str(error))
    else:policy=prefer_performance_cores()
import cv2
from align_capture import align_capture
cv2.setNumThreads(3)
align_capture(args.capture,args.output,cache_dir=args.cache_dir)
(args.output/'cpu-policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf8')
