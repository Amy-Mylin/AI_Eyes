"""从盒端只读快照生成可审查补丁；不执行旧 owner，不接触设备。"""
import difflib
import hashlib
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


BASE = Path(__file__).resolve().parent
SNAPSHOT = BASE / 'evidence' / 'producer-source' / 'dual_rgb_depth_check.py.txt'
PATCH = BASE / 'owner_integration.patch'
OWNER_SHA256 = '8323b5e0f61ca3aa9d8e20ab4d6f4b6d3124ed31330ccc44278728b3389c0170'
FOCUS_SHA256 = 'bd5d40b32c3dd1ab33363dcc6ef67ef348a7bf59a8c6d2d95eca7d4dd98f30fb'
CONFIG_SNAPSHOT_SHA256 = 'e44a7a51b23836cfcc62ebfb7384dbd1744f2e644601017425ab766cb55b67ad'
# 发布补丁锁定值在生成后填写；check/apply 必须同时验证本值和重新生成内容。
PATCH_SHA256 = 'c80e1f86b412007f39416bd40252cad4f5acd8079c3f78311eb6b7903953a687'
FOCUS_SNAPSHOT = BASE / 'evidence' / 'producer-source' / 'imx708_focus.py.txt'
CONFIG_SNAPSHOT = BASE / 'evidence' / 'producer-source' / 'focus-capture.json'
OWNER_REL = Path('camera-imx708-validation/app/dual_rgb_depth_check.py')
FOCUS_REL = Path('camera-imx708-validation/app/imx708_focus.py')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def locked_bytes(path: Path, expected: str) -> bytes:
    actual_bytes = path.read_bytes()
    actual = digest(actual_bytes)
    if actual != expected:
        detail = ''
        if path == SNAPSHOT or path.name == OWNER_REL.name:
            try:
                reference = SNAPSHOT.read_bytes().decode('utf8').splitlines(keepends=True)
                current = actual_bytes.decode('utf8').splitlines(keepends=True)
                detail = '\n' + ''.join(list(difflib.unified_diff(reference, current,
                    fromfile='reviewed owner', tofile=str(path)))[:24])
            except UnicodeDecodeError:
                pass
        raise ValueError(f'{path}: SHA256 expected={expected} actual={actual}{detail}')
    return actual_bytes


def verify_snapshots() -> bytes:
    owner = locked_bytes(SNAPSHOT, OWNER_SHA256)
    locked_bytes(FOCUS_SNAPSHOT, FOCUS_SHA256)
    # 这份 JSON 是审核时参考快照，不是运行时可调配置的版本门。
    locked_bytes(CONFIG_SNAPSHOT, CONFIG_SNAPSHOT_SHA256)
    return owner


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError('盒端快照已变化，接线锚点不唯一：' + before[:60])
    return text.replace(before, after, 1)


def candidate(source: str) -> str:
    actual = digest(source.encode('utf8'))
    if actual != OWNER_SHA256:
        raise ValueError(f'owner source SHA256 expected={OWNER_SHA256} actual={actual}')
    text = replace_once(source,
        'import json\n', 'import argparse\nimport json\nimport sys\n',)
    text = replace_once(text,
        'from imx708_focus import CONFIG, motor_write, set_focus\n',
        '''parser = argparse.ArgumentParser()
parser.add_argument('--device', action='store_true')
parser.add_argument('--profiles', type=Path)
args = parser.parse_args()
if not args.device:
    print('只读预检：未指定 --device，未导入焦点控制或打开设备。')
    raise SystemExit(0)
if args.profiles is None:
    parser.error('--device 需要本轮 --profiles')
profiles = json.loads(args.profiles.read_text(encoding='utf8'))
if profiles.get('rgb', {}).get('size_hw') != [540, 960] or profiles.get('depth', {}).get('size_hw') != [480, 640]:
    parser.error('profile 必须对应现行 BGR 960x540 和 Z16 640x480 输出；不能直接套传感器 2304x1296 内参')
for name in ('rgb', 'depth'):
    stream = profiles[name]
    if not stream.get('device_id') or not stream.get('identity_kind'):
        parser.error(name + ' 缺本轮物理设备身份')
    k = stream.get('intrinsics')
    if k and k.get('size_hw') != stream['size_hw']:
        parser.error(name + ' 内参与实际输出尺寸不符')
if not profiles.get('run_id') or not profiles.get('session_id'):
    parser.error('本轮 run_id/session_id 缺失')
run_id = profiles['run_id']
# 校验路径在任何 mkdir、焦点模块导入、相机枚举或 I²C 调用之前完成。
sys.path.insert(0, str(Path(__file__).absolute().parents[2]))  # /home/mylin/Desktop/Eyes
from sensor_input.owner_path import validate_run_directory
try:
    output_path = validate_run_directory(run_id, __file__)
except ValueError as error:
    parser.error(str(error))
from imx708_focus import CONFIG, motor_write, set_focus
from sensor_input.input import RECEIVE_TIMEBASE_ID, RecordWriter
from sensor_input.owner_hook import DualOwnerHook
''')
    text = replace_once(text,
        '''out = root / "results" / "rgb-depth-check" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
settings = json.loads((CONFIG / "focus-capture.json").read_text())
scale = json.loads(Path("/home/mylin/Desktop/Eyes/d435i/results/door-depth-20261109-121424/scale.json").read_text())["meters_per_unit"]
''',
        '''run_id, session_id = profiles['run_id'], profiles['session_id']
# 两路均由当前 owner 的 time.monotonic_ns() 标记到帧，物理设备身份来自本轮 profile。
profiles['rgb']['host_timebase_id'] = RECEIVE_TIMEBASE_ID
profiles['depth']['host_timebase_id'] = RECEIVE_TIMEBASE_ID
out = output_path
out.mkdir(parents=True)
settings = json.loads((CONFIG / "focus-capture.json").read_text())
scale = (profiles['depth'].get('depth_scale_m')
         if profiles['depth'].get('scale_provenance') == 'current_profile' else None)
''')
    text = replace_once(text,
        'def depth_frames():\n', 'active_depth_proc = [None]\n\ndef depth_frames():\n')
    text = replace_once(text,
        '    cmd = ["v4l2-ctl","-d",device,"--set-fmt-video=width=640,height=480,pixelformat=Z16 ",\n',
        '''    # 防止 worker 尚未登记进程时主线程异常，stdout.read 永久阻塞。
    cmd = ["timeout","--signal=TERM","--kill-after=3s","25s",
           "v4l2-ctl","-d",device,"--set-fmt-video=width=640,height=480,pixelformat=Z16 ",
''')
    text = replace_once(text,
        '        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)\n',
        '        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)\n        active_depth_proc[0] = proc\n')
    text = replace_once(text,
        '                frames.append((time.monotonic(),np.frombuffer(data,"<u2").reshape(480,640)))\n',
        '''                arrived_ns = time.monotonic_ns()
                hook.on_depth_bytes(data, width=640, height=480, host_arrival_ns=arrived_ns)
                frames.append((arrived_ns/1e9,np.frombuffer(data,"<u2").reshape(480,640)))
''')
    text = replace_once(text,
        '            proc.wait()\n    return frames\n',
        '            proc.wait()\n            active_depth_proc[0] = None\n    return frames\n')
    text = replace_once(text,
        '''cap = color()
assert cap.isOpened()
colors = []
try:
''',
        '''cap = color()
assert cap.isOpened()
colors = []
hook = DualOwnerHook(run_id=run_id, session_id=session_id, profiles=profiles, allow_device=True)
record = None
try:
''')
    text = replace_once(text,
        '''    motor_write(2,0)
    set_focus(settings["focus_position"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(depth_frames)
''',
        '''    motor_write(2,0)
    set_focus(settings["focus_position"])
    record = RecordWriter(out / 'sensor-record')
    hook.start([record.write])
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(depth_frames)
''')
    text = replace_once(text,
        '''            colors.append((time.monotonic(),cv2.imencode(".jpg",pic)[1]))
        depths = future.result(timeout=3)
finally:
    cap.release()
''',
        '''            arrived_ns = time.monotonic_ns()
            hook.on_color_read(ok, pic, host_arrival_ns=arrived_ns)
            colors.append((arrived_ns/1e9,cv2.imencode(".jpg",pic)[1]))
        depths = future.result(timeout=3)
    except Exception as error:
        owned = active_depth_proc[0]
        if owned is not None and owned.poll() is None:
            owned.kill()  # 仅结束本轮启动的 v4l2-ctl，解除 stdout.read 阻塞。
        hook.fail(error)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
except Exception as error:
    hook.fail(error)
    raise
finally:
    cap.release()
    try:
        hook.stop()
    finally:
        if record is not None: record.close()
''')
    text = replace_once(text,
        '    center_m = float(np.median(patch)*scale) if patch.size else None\n',
        '    center_m = float(np.median(patch)*scale) if patch.size and scale is not None else None\n')
    text = replace_once(text,
        '    vis = cv2.applyColorMap(np.uint8(np.clip(depth.astype(float)*scale/4,0,1)*255),cv2.COLORMAP_TURBO)\n',
        '''    visual_fraction = depth.astype(float)*scale/4 if scale is not None else depth.astype(float)/65535
    vis = cv2.applyColorMap(np.uint8(np.clip(visual_fraction,0,1)*255),cv2.COLORMAP_TURBO)
''')
    return text


def render_patch(owner: bytes) -> tuple[bytes, str]:
    actual = digest(owner)
    if actual != OWNER_SHA256:
        raise ValueError(f'owner source SHA256 expected={OWNER_SHA256} actual={actual}')
    original = owner.decode('utf8')
    if original.encode('utf8') != owner:
        raise ValueError('owner 原始字节不能无损 UTF-8 往返')
    changed = candidate(original)
    compile(changed, 'dual_rgb_depth_check.py', 'exec')
    diff = ''.join(difflib.unified_diff(original.splitlines(keepends=True),
        changed.splitlines(keepends=True),
        fromfile='a/camera-imx708-validation/app/dual_rgb_depth_check.py',
        tofile='b/camera-imx708-validation/app/dual_rgb_depth_check.py'))
    return diff.encode('utf8'), changed


def check_patch(owner: bytes) -> str:
    expected_patch, changed = render_patch(owner)
    actual_patch = locked_bytes(PATCH, PATCH_SHA256)
    if actual_patch != expected_patch:
        raise ValueError('发布补丁与锁定 owner 重新生成的内容不一致')
    return changed


def check_workspace(workspace: Path, owner: bytes) -> Path:
    workspace = workspace.resolve(strict=True)
    target = workspace / OWNER_REL
    focus = workspace / FOCUS_REL
    expected_module = workspace / 'camera-imx708-validation'
    expected_app = expected_module / 'app'
    if (expected_module.resolve() != expected_module or expected_app.resolve() != expected_app or
            target.resolve() != target or focus.resolve() != focus or
            target.is_symlink() or focus.is_symlink()):
        raise ValueError('owner 或焦点脚本路径经链接偏离指定 workspace')
    locked_bytes(target, OWNER_SHA256)
    locked_bytes(focus, FOCUS_SHA256)
    check_patch(owner)
    subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(PATCH)], cwd=workspace, check=True)
    return target


def verify_generated_patch(owner: bytes, changed: str):
    original = owner.decode('utf8')
    with tempfile.TemporaryDirectory(dir=BASE) as work:
        target = Path(work) / 'camera-imx708-validation' / 'app' / 'dual_rgb_depth_check.py'
        target.parent.mkdir(parents=True)
        target.write_bytes(owner)
        subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--check', str(PATCH)], cwd=work, check=True)
        subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(PATCH)], cwd=work, check=True)
        applied = target.read_text(encoding='utf8')
        if applied != changed:
            raise AssertionError('临时 apply 后内容与候选不一致')
        if '"timeout","--signal=TERM","--kill-after=3s","25s"' not in applied:
            raise AssertionError('深度子进程缺有限执行时限')
        compile(applied, str(target), 'exec')
        check = subprocess.run([sys.executable, str(target)], cwd=work,
                               text=True, capture_output=True, check=True)
        if '未导入焦点控制或打开设备' not in check.stdout:
            raise AssertionError('默认只读预检未生效')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='generate',
                        choices=('generate', 'check', 'apply'))
    parser.add_argument('--workspace', type=Path, help='Eyes 根目录；check/apply 必填')
    args = parser.parse_args()
    owner = verify_snapshots()
    if args.action == 'generate':
        patch_bytes, changed = render_patch(owner)
        actual = digest(patch_bytes)
        if actual != PATCH_SHA256:
            raise ValueError(f'生成补丁 SHA256 expected={PATCH_SHA256} actual={actual}')
        PATCH.write_bytes(patch_bytes)
        check_patch(owner)
        verify_generated_patch(owner, changed)
        print(f'generated {PATCH} sha256={actual}')
        return
    if args.workspace is None:
        parser.error('check/apply 必须传 --workspace')
    target = check_workspace(args.workspace, owner)
    if args.action == 'check':
        print(f'checked {target} owner_sha256={OWNER_SHA256} patch_sha256={PATCH_SHA256}')
        return
    subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', str(PATCH)], cwd=args.workspace.resolve(), check=True)
    changed = render_patch(owner)[1]
    if target.read_bytes() != changed.encode('utf8'):
        raise AssertionError('应用后目标与锁定候选字节不一致')
    print(f'applied {target} patch_sha256={PATCH_SHA256}')


if __name__ == '__main__':
    main()
