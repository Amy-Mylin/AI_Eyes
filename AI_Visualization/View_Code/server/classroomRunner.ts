import { spawn } from 'node:child_process';
import type { ChildProcessWithoutNullStreams } from 'node:child_process';

// 冻结的盒端发布路径与依赖仅由主控部署确认，不接受浏览器输入。
const replayScript =
  '/home/mylin/Desktop/Eyes/spatial_check/releases/observation_ground_ebc308272835/Main_Control/spatial_check/classroom_runner.py';
const liveScript =
  '/home/mylin/Desktop/Eyes/control_stack/releases/classroom_guidance_524fdd0114da/app/Main_Control/spatial_check/contract_candidate/run_live_contract.py';
const alias = 'ai-eyes';

export function classroomRunnerArgs(mode: 'live' | 'replay', localRunId: string): string[] {
  const args = [
    '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
    alias, 'env',
    'PYTHONPATH=/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581',
    'PYTHONDONTWRITEBYTECODE=1', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=4',
    'python3', '-u', '-B', mode === 'live' ? liveScript : replayScript, '--start',
  ];
  if (mode === 'live') {
    args.push('--ui-run-id', localRunId, '--output-ready',
      '/home/mylin/Desktop/Eyes/control_stack/results/classroom_output_20261115/ready.json',
      '--intent-socket', '/home/mylin/Desktop/Eyes/control_stack/live_control.sock',
      '--intent-ready', '/home/mylin/Desktop/Eyes/control_stack/live_control_ready.json',
      '--enable-control-mic', '--launch-output-if-needed', '--guidance-policy',
      '--guidance-config', '/home/mylin/Downloads/peizhi/spatial_check/classroom-guidance-candidate.json');
  } else {
    args.push('--mode', 'replay');
  }
  return args;
}

export function spawnClassroomRunner(mode: 'live' | 'replay', localRunId: string):
  ChildProcessWithoutNullStreams {
  const args = classroomRunnerArgs(mode, localRunId);
  return spawn('ssh', args, {
    shell: false, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true,
  });
}

