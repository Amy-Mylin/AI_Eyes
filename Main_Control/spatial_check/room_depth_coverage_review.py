"""只用本机已提取的原生 RGB/Z16 配对检查房间中央光学视野深度。"""

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
ROOM_ID = 'selfroom_1794475302856_20261112_172352_141df5dd'
EXTRACT = WORKSPACE / 'target' / 'room_detail_1794476263082'
CALIBRATION = WORKSPACE / 'Moxing' / 'gaosipomo_lab' / '房间采集_20261112_172352' / 'calibration.json'
CORRIDOR = ROOT / 'results' / 'volume_capture_20261112'
OUTPUT = ROOT / 'results' / 'room_depth_coverage_20261112'
COPIES = WORKSPACE / 'Scene_Capture' / 'captures' / ROOM_ID / 'analysis_samples'
ROI = (280, 180, 368, 310)  # 半开，原生深度像素；不是离地高度。
PLANES = (0.5, 1.0, 1.5, 2.0, 2.5)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def z16(path):
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16') or image.size != (640, 480):
            raise ValueError(f'原生 Z16 PNG 格式/尺寸不符: {path}')
        raw = np.asarray(image)
    if raw.dtype.kind not in 'iu' or raw.min() < 0 or raw.max() > 65535:
        raise ValueError(f'Z16 像素范围不符: {path}')
    return raw


def rgb_shape(path):
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode != 'RGB' or image.size != (640, 480):
            raise ValueError(f'原始 RGB PNG 格式/尺寸不符: {path}')


def classify(raw, scale):
    x0, y0, x1, y1 = ROI
    pixels = raw[y0:y1, x0:x1]
    depth = pixels.astype(float) * scale
    invalid = (pixels == 0) | (pixels == 65535)
    too_near = (~invalid) & (depth <= 0.1)
    near = (~invalid) & (depth > 0.1) & (depth < 8.0)
    far = (~invalid) & (depth >= 8.0)
    quantiles = (np.percentile(depth[near], [5, 50, 95]).tolist()
                 if np.any(near) else None)
    planes = {}
    for plane in PLANES:
        # 每条射线仅支持所见首表面之前；表面及其后均不计为空。
        clear = near & (depth > plane + 0.05)
        surface_front = near & (depth <= plane + 0.05)
        planes[str(plane)] = {
            'clear_before_return': int(np.count_nonzero(clear)),
            'surface_at_or_before_plane': int(np.count_nonzero(surface_front)),
            'clear_fraction_all_roi_pixels': float(np.mean(clear)),
            'surface_fraction_all_roi_pixels': float(np.mean(surface_front)),
        }
    return {
        'pixels': int(pixels.size),
        'zero': int(np.count_nonzero(pixels == 0)),
        'saturated_65535': int(np.count_nonzero(pixels == 65535)),
        'invalid_total': int(np.count_nonzero(invalid)),
        'nonzero_below_or_equal_0p1m': int(np.count_nonzero(too_near)),
        'valid_0p1_to_8m': int(np.count_nonzero(near)),
        'far_at_least_8m': int(np.count_nonzero(far)),
        'depth_valid_quantiles_p05_p50_p95_m': quantiles,
        'planes': planes,
    }


def valid_roi_depths(raw, scale):
    x0, y0, x1, y1 = ROI
    pixels = raw[y0:y1, x0:x1]
    depth = pixels.astype(float) * scale
    return depth[(pixels != 0) & (pixels != 65535) & (depth > 0.1) & (depth < 8)]


def control():
    raw = np.zeros((480, 640), dtype=np.uint16)
    raw[180, 280:285] = [0, 65535, 300, 1000, 9000]
    result = classify(raw, 0.001)
    if (result['valid_0p1_to_8m'] != 2 or result['far_at_least_8m'] != 1
            or result['planes']['0.5']['clear_before_return'] != 1
            or result['planes']['0.5']['surface_at_or_before_plane'] != 1
            or result['planes']['1.5']['clear_before_return'] != 0
            or result['planes']['1.5']['surface_at_or_before_plane'] != 2):
        raise ValueError('真实分类入口误计0/65535/远回波或穿透近表面')
    return {'synthetic_z16_mm_at_roi_first_row': [0, 65535, 300, 1000, 9000],
            'actual_classify_at_0p5m': result['planes']['0.5'],
            'actual_classify_at_1p5m': result['planes']['1.5']}


def audit_archive(sources, chosen_path):
    path = EXTRACT / 'frames.tar'
    expected = {'chosen.json': sha(chosen_path)}
    for item in sources:
        expected[f"images/{item['name']}"] = item['rgb_sha256']
        expected[f"depth/{item['name']}"] = item['depth_sha256']
    with tarfile.open(path, 'r') as archive:
        files = [member for member in archive.getmembers() if member.isfile()]
        if len(files) != len(expected) or {member.name for member in files} != set(expected):
            raise ValueError('frames.tar 文件成员与319份来源文件不一致')
        for member in files:
            stream = archive.extractfile(member)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected[member.name]:
                raise ValueError(f'frames.tar 成员内容不一致: {member.name}')
    return {'path': str(path), 'sha256': sha(path),
            'regular_file_members': len(files), 'matching_source_members': len(expected)}


def summarize_group(rows, depths):
    if not rows:
        raise ValueError('无可统计深度帧')
    pooled = np.concatenate(depths)
    return {
        'frames': len(rows),
        'valid_fraction_mean': float(np.mean([r['valid_0p1_to_8m'] / r['pixels'] for r in rows])),
        'invalid_fraction_mean': float(np.mean([r['invalid_total'] / r['pixels'] for r in rows])),
        'far_fraction_mean': float(np.mean([r['far_at_least_8m'] / r['pixels'] for r in rows])),
        'plane_clear_fraction_mean': {str(p): float(np.mean([
            r['planes'][str(p)]['clear_fraction_all_roi_pixels'] for r in rows])) for p in PLANES},
        'plane_surface_fraction_mean': {str(p): float(np.mean([
            r['planes'][str(p)]['surface_fraction_all_roi_pixels'] for r in rows])) for p in PLANES},
        'valid_depth_median_median_m': float(np.median([
            r['depth_valid_quantiles_p05_p50_p95_m'][1] for r in rows
            if r['depth_valid_quantiles_p05_p50_p95_m'] is not None])),
        'pooled_valid_depth_p05_p50_p95_m': np.percentile(pooled, [5, 50, 95]).tolist(),
    }


def main():
    chosen_path = EXTRACT / 'chosen.json'
    chosen = read(chosen_path)
    calibration = read(CALIBRATION)
    corridor = read(CORRIDOR / 'manifest.json')
    if not isinstance(chosen, dict) or not chosen:
        raise ValueError('配对清单为空或类型错误')
    depth_intr = calibration['depth']
    color_intr = calibration['color']
    if (depth_intr['width'], depth_intr['height'], color_intr['width'], color_intr['height']) != (640, 480, 640, 480):
        raise ValueError('RGB/深度校准尺寸不一致')
    if any(abs(depth_intr[key] - corridor['depth']['intrinsics'][mapped]) > 1e-6
           for key, mapped in (('fx', 'fx'), ('fy', 'fy'), ('ppx', 'cx'), ('ppy', 'cy'))):
        raise ValueError('房间深度内参与同源 D435i 记录不一致')
    scale = calibration['depth_scale_m']
    if not 0 < scale < 0.01 or abs(scale - corridor['depth']['scale_m']) > 1e-9:
        raise ValueError('深度单位与同源记录不一致')
    if depth_intr['coeffs'] != [0.0] * 5 or depth_intr['model'] != 'distortion.brown_conrady':
        raise ValueError('原生深度图针孔模型条件不符')
    for intr in (depth_intr, color_intr):
        if not np.isfinite([intr['fx'], intr['fy'], intr['ppx'], intr['ppy'], *intr['coeffs']]).all():
            raise ValueError('校准内参含非有限值')
    transform = calibration['depth_to_color']
    if (len(transform['rotation']) != 9 or len(transform['translation']) != 3
            or not np.isfinite(transform['rotation'] + transform['translation']).all()):
        raise ValueError('RGB/深度校准外参无效')
    rgb_files = {p.name for p in (EXTRACT / 'images').glob('*.png')}
    depth_files = {p.name for p in (EXTRACT / 'depth').glob('*.png')}
    if set(chosen) != rgb_files or set(chosen) != depth_files:
        raise ValueError('chosen 与已提取 RGB/Z16 文件未逐一匹配')

    ordered = sorted(chosen.items(), key=lambda pair: pair[1][0])
    previous = None
    room_rows = []
    room_depths = []
    sources = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, pair in ordered:
        if not isinstance(pair, list) or len(pair) != 4:
            raise ValueError(f'配对元数据无效: {name}')
        color_number, timestamp_ms, depth_number, delta_ms = pair
        if (not isinstance(color_number, int) or not isinstance(depth_number, int)
                or not np.isfinite(timestamp_ms) or not np.isfinite(delta_ms)
                or abs(delta_ms) > 40):
            raise ValueError(f'配对帧号/时差无效: {name}')
        if previous is not None and (color_number <= previous[0] or timestamp_ms <= previous[1]
                                     or depth_number <= previous[2]):
            raise ValueError(f'配对帧号或时间未单调: {name}')
        previous = (color_number, timestamp_ms, depth_number)
        rgb = EXTRACT / 'images' / name
        depth = EXTRACT / 'depth' / name
        rgb_shape(rgb)
        raw = z16(depth)
        rgb_hash = sha(rgb)
        depth_hash = sha(depth)
        for kind, source, expected in (('images', rgb, rgb_hash), ('depth', depth, depth_hash)):
            destination = COPIES / kind / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if sha(destination) != expected:
                    raise ValueError(f'已复制样本内容冲突: {destination}')
            else:
                shutil.copy2(source, destination)
                if sha(destination) != expected:
                    raise ValueError(f'样本复制后哈希不符: {destination}')
        stats = classify(raw, scale)
        room_depths.append(valid_roi_depths(raw, scale))
        stats.update(file=name, color_frame_number=color_number, color_timestamp_ms=timestamp_ms,
                     depth_frame_number=depth_number, delta_ms=delta_ms)
        room_rows.append(stats)
        sources.append({'name': name, 'color_frame_number': color_number,
                        'color_timestamp_ms': timestamp_ms, 'depth_frame_number': depth_number,
                        'delta_ms': delta_ms,
                        'rgb_original': str(rgb), 'rgb_sha256': rgb_hash,
                        'depth_original': str(depth), 'depth_sha256': depth_hash,
                        'rgb_copy': str(COPIES / 'images' / name),
                        'depth_copy': str(COPIES / 'depth' / name)})

    corridor_groups = {}
    corridor_integrity = read(CORRIDOR / 'integrity.json')
    if corridor_integrity['session_id'] != corridor['session_id']:
        raise ValueError('走廊完整性记录与采集会话不一致')
    for index in (1, 4):
        stage = corridor['stages'][index]
        label = stage['label']
        rows = []
        depth_samples = []
        for frame in stage['frames']:
            path = CORRIDOR / f'{index:02d}_{label}' / frame['file']
            relative = f'{index:02d}_{label}/{frame["file"]}'
            if sha(path) != corridor_integrity['files_sha256'].get(relative):
                raise ValueError(f'走廊原深度哈希不匹配: {relative}')
            raw = z16(path)
            stats = classify(raw, corridor['depth']['scale_m'])
            depth_samples.append(valid_roi_depths(raw, corridor['depth']['scale_m']))
            stats.update(file=str(path), frame_number=frame['frame_number'])
            rows.append(stats)
        if len(rows) != 18:
            raise ValueError(f'{label} 不是18帧对照')
        corridor_groups[label] = {'aggregate': summarize_group(rows, depth_samples), 'frames': rows}
    if len(room_rows) != len(chosen):
        raise ValueError('房间样本统计数量不完整')
    for original, destination in ((chosen_path, COPIES / 'chosen.json'),
                                  (CALIBRATION, COPIES / 'calibration.json')):
        if destination.exists():
            if sha(destination) != sha(original):
                raise ValueError(f'已复制元数据内容冲突: {destination}')
        else:
            shutil.copy2(original, destination)
            if sha(destination) != sha(original):
                raise ValueError(f'元数据复制后哈希不符: {destination}')
    archive = audit_archive(sources, chosen_path)
    source_manifest = {
        'schema': 'room-analysis-sources.v1',
        'reported_origin_db3': f'/home/mylin/Desktop/Eyes/classroom_scan/results/{ROOM_ID}/room_rgbd.db3',
        'reported_origin_db3_evidence': '原采集聊天01a1c41a-8c08-73c3-9444-e3a6d6bedcc4实际sqlite3.connect读取；本轮未重连盒端',
        'origin_db3_available_locally': False,
        'selection': '提取者每6帧按Laplacian清晰度择优；仅提取样本，不代表整段稳定率',
        'local_frames_tar': archive,
        'chosen_original': str(chosen_path), 'chosen_sha256': sha(chosen_path),
        'chosen_copy': str(COPIES / 'chosen.json'),
        'calibration_original': str(CALIBRATION), 'calibration_sha256': sha(CALIBRATION),
        'calibration_copy': str(COPIES / 'calibration.json'),
        'paired_source_files': sources,
    }
    save(COPIES / 'source_manifest.json', source_manifest)
    save(OUTPUT / 'room_frames.json', room_rows)
    summary = {
        'schema': 'room-depth-coverage-review.v1',
        'coordinate': 'native_depth_pixel_roi；光轴前方原生深度z截面；光学视野中部，不是离地高度或地面坐标',
        'roi_xyxy_half_open': list(ROI),
        'planes_native_depth_z_m': list(PLANES),
        'surface_guard_margin_m': 0.05,
        'surface_definition': '表面读数≤截面z+0.05米计在截面或之前，截面后不得算射线支持',
        'room_extracted_pairs': len(room_rows),
        'room_color_frame_range': [ordered[0][1][0], ordered[-1][1][0]],
        'room_depth_frame_range': [ordered[0][1][2], ordered[-1][1][2]],
        'room_pair_abs_delta_ms_max': float(max(abs(pair[3]) for _, pair in ordered)),
        'room': summarize_group(room_rows, room_depths),
        'corridor': corridor_groups,
        'source_manifest': str(COPIES / 'source_manifest.json'),
        'source_manifest_sha256': sha(COPIES / 'source_manifest.json'),
        'producer_sha256': {'room_depth_coverage_review.py': sha(Path(__file__))},
        'display_original_copies': [str(COPIES / 'images' / name)
                                    for name in (ordered[0][0], ordered[len(ordered) // 2][0], ordered[-1][0])],
        'control': control(),
        'movement_permission': False,
        'limits': [
            '只看原生深度像素中部；房间图像主要是柜面和桌面，地面视野不齐，未拟合地面或身体通路。',
            '选择器每6帧取Laplacian最清晰图，所统计仅为提取样本，不能推出整段帧率或稳定率。',
            'chosen保存配对原时间但未保存SDK时间域；本轮未取得房间地面标定和相机位姿。',
            '高斯渲染与模型不作为障碍真值；未测相机运动、房间位姿或量距误差。',
            '盒端原DB3绝对路径来自原采集聊天实际读取证据；本轮仅核本机frames.tar和提取样本，未重连盒端或核DB3全段。',
            '0、65535和超过8米返回均不证明穿透；近表面只支持它之前的截面。',
        ],
    }
    save(OUTPUT / 'summary.json', summary)
    print('room pairs', len(room_rows), 'corridor frames', 36)
    print(OUTPUT / 'summary.json')


if __name__ == '__main__':
    main()
