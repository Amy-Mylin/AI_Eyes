"""只从已存真实记录制作比赛素材，不采集或运行感知模型。"""

import hashlib
import json
import runpy
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image


sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SESSION = 'classroom_live_20261115T064209Z_62d5'
CAPTURE = ROOT / 'Main_Control/integration/results/wearable_first_20261115' / SESSION
REVIEW = ROOT / 'Main_Control/integration/results/wearable_first_20261115/review'
CALIBRATION = ROOT / 'Scene_Capture/evidence/scan_upgrade_20261113/pose_graph/calibration.json'
SCENE = ROOT / 'Scene_Capture/captures/20261109_165408'
SEQUENCES = (3435, 3439, 3580)
LOCAL = timezone(timedelta(hours=8))
RANGE_M = (0.3, 4.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_time(milliseconds):
    return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).astimezone(
        LOCAL).isoformat(timespec='milliseconds')


def colorize(raw, scale):
    valid = (raw != 0) & (raw != 65535)
    ratio = np.clip((raw.astype(np.float32) * scale - RANGE_M[0])
                    / (RANGE_M[1] - RANGE_M[0]), 0, 1)
    picture = np.empty((*raw.shape, 3), dtype=np.uint8)
    picture[:] = [48, 57, 68]
    picture[valid, 0] = (236 - 169 * ratio[valid]).astype(np.uint8)
    picture[valid, 1] = (151 - 47 * ratio[valid]).astype(np.uint8)
    picture[valid, 2] = (77 + 153 * ratio[valid]).astype(np.uint8)
    return Image.fromarray(picture, 'RGB')


def main():
    records = [json.loads(line) for line in
               (CAPTURE / 'events.jsonl').read_text(encoding='utf-8').splitlines()
               if line.strip()]
    source = next(row for row in records if row['kind'] == 'source')
    observations = {row['seq']: row for row in records if row['kind'] == 'observation'}
    first_sdk_ms = observations[min(observations)]['original']['depthTimestampMs']
    audio = {
        seq: [row for row in records
              if row['kind'] == 'audio' and row.get('sourceSeq') == seq]
        for seq in SEQUENCES
    }
    review = json.loads((REVIEW / 'first_walk_audio_audit.json').read_text(encoding='utf-8'))
    if review['source'] != SESSION:
        raise ValueError('音频审核会话不符')
    audited = {item['seq']: item for item in review['events']}
    extr = json.loads(CALIBRATION.read_text(encoding='utf-8'))['depth_to_color']
    project = runpy.run_path(str(REVIEW / 'first_walk_audio_audit.py'))['project_close_points']
    frames = []
    for seq in SEQUENCES:
        row = observations[seq]
        fact = row['observationRecovery']['frontSurface']
        rgb_source = CAPTURE / f'{seq:06}.jpg'
        z16_source = CAPTURE / f'{seq:06}.png'
        raw = np.asarray(Image.open(z16_source), dtype=np.uint16)
        if (raw.shape != (480, 640) or Image.open(rgb_source).size != (640, 480)
                or row['session'] != SESSION or row['sourceEpoch'] != 1
                or fact['sourceRef'] != f'{SESSION}:epoch1:{seq}'):
            raise ValueError(f'{seq}图像和事件不同源')
        rgb_name = f'f{seq}_rgb.jpg'
        z16_name = f'f{seq}_z16.png'
        depth_name = f'f{seq}_depth.png'
        shutil.copyfile(rgb_source, OUT / rgb_name)
        shutil.copyfile(z16_source, OUT / z16_name)
        colorize(raw, source['depthScaleM']).save(OUT / depth_name)
        overlay_name = None
        projection = None
        if seq == 3439:
            info, points = project(raw, fact, source, extr)
            expected = audited[seq]
            if ((info['projectedInsideColor'],
                 info['currentCloseSupportInLoggedBox']) != (1326, 1340)
                    or info['projectedInsideColor'] != expected['projectedInsideColor']
                    or info['currentCloseSupportInLoggedBox'] !=
                    expected['currentCloseSupportInLoggedBox']):
                raise ValueError('审核投影点数无法复核')
            rgba = np.zeros((480, 640, 4), dtype=np.uint8)
            pix = points.astype(int)
            rgba[pix[:, 1], pix[:, 0]] = [255, 219, 65, 225]
            overlay_name = 'f3439_rgb_audited_overlay.png'
            Image.fromarray(rgba, 'RGBA').save(OUT / overlay_name)
            projection = {
                'insideColorPoints': 1326, 'sourceBoxPoints': 1340,
                'uniqueOverlayPixels': int(np.count_nonzero(rgba[:, :, 3])),
                'meaning': '审核投影的本帧近差点，不是椅子轮廓或彩色图通行框',
            }
        actual_audio = audio[seq]
        receipt = audited.get(seq)
        if receipt:
            if (len(actual_audio) != 2
                    or actual_audio[0]['state'] != 'started'
                    or actual_audio[1]['state'] != receipt['terminal']
                    or actual_audio[0]['text'] != '停！'):
                raise ValueError(f'{seq}实际声音回执不符')
        elif actual_audio:
            raise ValueError(f'{seq}存在未解释的声音回执')
        original = row['original']
        stamp = original['depthTimestampMs']
        frames.append({
            'seq': seq, 'rgb': 'assets/' + rgb_name,
            'depth': 'assets/' + depth_name,
            'rawDepth': 'assets/' + z16_name,
            'overlay': 'assets/' + overlay_name if overlay_name else None,
            'bbox': fact['bbox'],
            'bboxCoordinates': 'D435i深度原像素[x0,y0,x1,y1]',
            'depthM': round(fact['axialDistanceM'], 3)
            if fact['axialDistanceM'] is not None else None,
            'depthMeaning': '镜头中央近可见表面的轴向深度，非脚前或通行许可',
            'state': row['state'], 'text': row['text'],
            'spoken': actual_audio[0]['text'] if actual_audio else None,
            'receipt': actual_audio[-1]['state'] if actual_audio else None,
            'latencyMs': receipt['observationToStartedMs'] if receipt else None,
            'playedMs': receipt['playedMs'] if receipt else None,
            'offsetS': round((stamp - first_sdk_ms) / 1000, 3),
            'capturedAtLocal': local_time(stamp),
            'captureClock': original['depthClock'],
            'sourceNs': row['observedNs'], 'sourceEpoch': row['sourceEpoch'],
            'depthFrame': original['depthFrame'],
            'colorFrame': original['colorFrame'],
            'depthTimestampMs': stamp,
            'colorTimestampMs': original['colorTimestampMs'],
            'validDepthPercent': round(100 * np.count_nonzero(
                (raw != 0) & (raw != 65535)) / raw.size, 1),
            'movementPermission': False,
            'projection': projection,
            'sourceSha256': {'rgb': sha(rgb_source), 'z16': sha(z16_source)},
        })
    scene_image = SCENE / 'reconstruction/fit/eval_2100/f00055.png'
    scene_rgb = SCENE / 'rgb/f00055.png'
    scene_video = SCENE / 'comparison/点云与高斯同轨迹对照.mp4'
    capture_meta = json.loads((SCENE / 'capture.json').read_text(encoding='utf-8'))
    sample = next(row for row in capture_meta['samples'] if row['id'] == 'f00055')
    if sha(scene_image) == sha(scene_rgb):
        raise ValueError('高斯渲染与原RGB相同')
    shutil.copyfile(scene_image, OUT / 'gaussian_f00055.png')
    shutil.copyfile(scene_rgb, OUT / 'scene_rgb_f00055.png')
    shutil.copyfile(scene_video, OUT / 'pointcloud_gaussian_comparison.mp4')
    data = {
        'schema': 'ai-eyes-recorded-competition-assets.v1',
        'sourceSession': SESSION,
        'sessionStartSdkLocal': local_time(first_sdk_ms),
        'depthScaleMPerUnit': source['depthScaleM'],
        'depthLegend': {
            'rangeM': list(RANGE_M), 'nearColor': '橙色', 'farColor': '蓝色',
            'missingColor': '深灰色', 'missingRaw': [0, 65535],
            'validOutsideRange': '截到色标两端，不作为缺测',
        },
        'frames': frames,
        'scene': {
            'image': 'assets/gaussian_f00055.png',
            'referenceImage': 'assets/scene_rgb_f00055.png',
            'video': 'assets/pointcloud_gaussian_comparison.mp4',
            'sourceBatch': '20261109_165408',
            'captureStartedAtLocal': capture_meta['created_local'],
            'frameId': 'f00055',
            'frameCapturedAtLocal': local_time(sample['depth_timestamp_ms']),
            'frameCaptureClock': sample['depth_clock'],
            'kind': '已存真实RGB-D的离线高斯渲染',
            'separateFromWearableSession': True,
            'videoKind': '11/9独立场景点云与高斯同轨迹离线对照，非佩戴会话同步',
            'sourceSha256': {
                'render': sha(scene_image), 'rgbReference': sha(scene_rgb),
                'video': sha(scene_video),
            },
        },
    }
    (OUT / 'data.js').write_text(
        'globalThis.DEMO = ' + json.dumps(data, ensure_ascii=False, indent=2,
                                         allow_nan=False) + ';\n',
        encoding='utf-8',
    )
    print('frames', SEQUENCES)
    print('f3439 projected', frames[1]['projection'])
    print('gaussian render sha', sha(scene_image))


if __name__ == '__main__':
    main()
