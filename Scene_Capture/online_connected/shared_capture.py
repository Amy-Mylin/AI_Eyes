"""复用主控已保存的彩深帧与SDK标定，按观察时间重建同一场景。"""
import json
from pathlib import Path
import cv2
from navigation import Frame


def shared_frames(folder, calibration_path, frame_ids=None):
    folder=Path(folder)
    calibration=json.loads(Path(calibration_path).read_text())
    records=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    sources=[row for row in records if row.get('kind')=='source']
    if not sources:
        raise ValueError('共享采集缺少SDK来源元数据')
    for source in sources:
        if source['depthSerial']!=calibration['serial']:
            raise ValueError('共享采集设备和标定设备不符')
        for name,target in [('colorIntrinsics','color'),('depthIntrinsics','depth')]:
            for key in ('width','height','fx','fy','ppx','ppy'):
                source_key={'ppx':'cx','ppy':'cy'}.get(key,key)
                measured=source[name].get(key,source[name].get(source_key))
                if measured is None or abs(measured-calibration[target][key])>1e-5:
                    raise ValueError('共享采集内参与SDK标定不符')
        if abs(source['depthScaleM']-calibration['depth_scale_m'])>1e-9:
            raise ValueError('共享采集深度比例和标定不符')
    observations=[row for row in records if row.get('kind')=='observation']
    if not observations:
        raise ValueError('共享采集没有已保存观察帧')
    first_ns=observations[0]['observedNs']
    for index,row in enumerate(observations,1):
        if frame_ids is not None and index not in frame_ids:continue
        stem=f"{row['seq']:06d}"
        color=cv2.imread(str(folder/(stem+'.jpg')))
        depth=cv2.imread(str(folder/(stem+'.png')),-1)
        if color is None or depth is None:
            raise ValueError('共享采集缺少同帧彩色或深度文件 '+stem)
        if color.shape[:2]!=(calibration['color']['height'],calibration['color']['width']) or depth.shape!=(calibration['depth']['height'],calibration['depth']['width']):
            raise ValueError('共享采集图像尺寸与SDK标定不符')
        original=row['original']
        if original['colorClock']!=original['depthClock']:
            raise ValueError('共享采集彩深时间域不同')
        delta=original['depthTimestampMs']-original['colorTimestampMs']
        stamp=1_000_000+(row['observedNs']-first_ns)/1e6
        yield Frame(folder.name,'shared-recording','shared-recording','rgbd',str(index),
                    original['colorFrame'],original['depthFrame'],stamp,stamp+delta,
                    'timestamp_domain.system_time','timestamp_domain.system_time',color,depth,calibration),{
                        'session':row['session'],'seq':row['seq'],'observed_ns':row['observedNs'],
                        'original_rgb_ms':stamp,'original_depth_ms':stamp+delta,
                        'gyro_rgb_clock':'recording.observed_time','depth_clock':'recording.observed_time',
                        'original_sdk':original}
