"""打包小型真实回放示例，不复制原始 DB3 或全部 samples。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import hashlib

base = Path(__file__).resolve().parent
evidence = base / 'evidence/surface_v1'
required = [base / n for n in ('surface_v1.py', 'replay_v1.py', 'check_surface_v1.py',
                                'check_replay_v1.py', 'interface_v1.py', 'compare_v1_v2.py',
                                'live_update.py', 'live_update_core.py','live_frame_binding.mjs',
                                'live_update.html','record_live.cjs','pose_register_v1.py',
                                'make_live_fixture_v1.py','make_pose_hash_manifest_v1.py',
                                'check_live_update_v1.py','check_live_frame_binding.mjs',
                                'check_pose_register_v1.py','check_frozen_pose_source_v1.py',
                                'requirements-v1.txt','requirements-device.txt',
                                'bootstrap-v1.ps1','开始三态现场更新.ps1','package_v1.py',
                                'check_package_links_v1.py',
                                'README-v1.md')]
required += [base/'evidence/legacy_ray_fusion_v2.py',base/'evidence/pose_source_hashes_v1.json',
             base/'gpu_view/node_modules/three/build/three.module.js']
required += [base/'evidence/live_update_v1'/name for name in
             ('connection_check.json','pose_check.json','frame_binding_check.json','frozen_source_check.json')]
required += [evidence / n for n in ('manifest.json', 'frames.jsonl', 'clear_events.jsonl',
    'clear_events.npz', 'moving_165408.json', 'summary.json', 'same_sample_comparison.json',
    '查看结果.html', '验证记录.md', '接口与待测.md')]
manifest = json.loads((evidence / 'manifest.json').read_text(encoding='utf8'))
for view in manifest['views']:
    key = Path(view['sample']).stem
    required.append(evidence / (key + '.npz'))
    for suffix in ('rgb.jpg','depth.png','before.png','after.png','cleared.png','current.png','unknown.png'):
        required.append(evidence / (key + '_' + suffix))
capture = base / 'captures/20261109_165408'
required += [p for p in (capture / 'comparison').iterdir() if p.is_file()]
required += [capture / 'reconstruction/depth_fused.ply', capture / 'reconstruction/fit/export_2100.ply',
             capture / 'window_recording.mp4', capture / 'screen_25s.jpg', capture / '结果说明.md']
gpu = capture / 'gpu_check'
required += [gpu / n for n in ('结果说明.md', 'summary.json', 'cloud_webgl.json',
    'gaussian_webgl.json', 'memory.json', 'cloud_gpu.png', 'gaussian_gpu.png',
    'GPU高斯实时渲染录制.mp4')]
required += [base / 'gpu_view/node_modules/three/LICENSE',
             base / 'gpu_view/node_modules/@mkkellogg/gaussian-splats-3d/LICENSE']
required += [p for p in (base/'fixtures/213545_v1').rglob('*') if p.is_file()]
required += [p for folder in ('fixture213545','pose165408','pose165408_frozen')
             for p in (base/'evidence/live_update_v1'/folder).iterdir() if p.is_file()]
if any(not p.is_file() for p in required):
    raise FileNotFoundError('先执行 replay_v1.py 生成示例输出')
dest = evidence / 'surface_v1-demo.zip'
with ZipFile(dest, 'w', ZIP_DEFLATED) as z:
    for path in required:
        z.write(path, path.relative_to(base.parent).as_posix())
    build={'schema':'scene-package-build.v1','code_version':'scene-live-output.v1 + scene-pose-display.v1',
        'files':[{'path':path.relative_to(base.parent).as_posix(),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
                 for path in required],
        'dependency_files':['Scene_Capture/requirements-v1.txt','Scene_Capture/requirements-device.txt'],
        'device_tested':False,'pose_source':'upstream offline depth-assisted pose, not COLMAP'}
    z.writestr('Scene_Capture/package_build_manifest_v1.json',json.dumps(build,ensure_ascii=False,indent=2))
    z.writestr('Scene_Capture/演示包说明.txt',
        '解压后直接打开 evidence/surface_v1/查看结果.html 查看真实抽样结果。\n'
        '包内有165408的点云、高斯PLY、7视角、5秒对比视频、GPU性能摘要和可看录制；直接打开 captures/20261109_165408/comparison/查看结果.html。\n'
        'GPU浏览器库未打包；所附两个第三方LICENSE仅供溯源，静态页面不调用它们。\n'
        '原始 DB3、全部 RGB-D 样本未复制；动态回放需原工程 captures 目录。\n'
        '包内31帧213545真实连续小夹具可用同一 live_update.py --source replay --capture fixtures/213545_v1 离线运行。\n'
        '165408有来源位姿的局部配准只打包预导出展示；重算还需上游位姿JSON和完整原始112组。\n'
        '重新运行 replay_v1.py 时必须把 20261109_213545_dynamic 和 20261109_165408 原始记录放回指定路径，缺失会报错。\n'
        'requirements-v1.txt 锁定纯离线回放环境；bootstrap-v1.ps1 在 Windows 建独立 .venv-v1。首次安装需联网获取wheel，已有环境可离线运行。\n')
print(dest, dest.stat().st_size)
