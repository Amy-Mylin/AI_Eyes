"""回放已确认手机走廊原片，保留真实PTS；缺米制输入时检验原型返回未知。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

def replay(video, output):
    output.mkdir(parents=True, exist_ok=False)
    source_sha = hashlib.sha256(video.read_bytes()).hexdigest()
    expected_sha = '603b1e34d09bdd433a72f251346dc56bc6e8f24448d3cdd76a351597ab9d6c71'
    if source_sha != expected_sha:
        raise ValueError('人工可见性边界只适用于已核的N04V05原片，当前文件SHA不符')
    probe = json.loads(subprocess.run([
        'ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)
    ], capture_output=True, text=True, check=True).stdout)
    video_stream = next(s for s in probe['streams'] if s['codec_type']=='video')
    if video_stream.get('time_base') != '1/90000':
        raise ValueError('原视频时间基与独立核验不符')
    frames = json.loads(subprocess.run([
        'ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp_time,best_effort_timestamp',
        '-of','json',str(video)
    ], capture_output=True, text=True, check=True).stdout)['frames']
    # 已由原片逐帧人工核验的显示帧索引，未用记忆核输出推导可见性。
    annotations = {902:'visible_chair_arm',903:'out_of_rgb_view',
        976:'out_of_rgb_view',977:'edge_pixels_identity_uncertain',978:'clearly_reentered'}
    rows = []
    for index in range(809, 1081):
        timestamp = float(frames[index]['best_effort_timestamp_time'])
        # 该输入没有位姿。适配层直接报缺输入，不给核心编配姿态或姿态时间。
        result = {'state':'unknown','reason':'metric_depth_and_pose_missing',
            'clock_id':'mp4-video-pts-1/90000','observed_s':timestamp,
            'camera_relative_m':None,'body_relative_m':None,
            'stop_suggested':True,'movement_permission':False,
            'producer':'missing_input_adapter','core_was_invoked':False}
        rows.append({'frame_index_zero_based':index,'pts':int(frames[index]['best_effort_timestamp']),
            'pts_s':timestamp,'rgb_visibility_manual':('out_of_rgb_view' if 903 <= index <= 976
                                                       else annotations.get(index,'not_labelled')),
            'metric_depth_available':False,'metric_pose_available':False,
            'body_relation_available':False,'missing_inputs':['metric_depth','metric_pose','camera_body_relation'],
            'result':result,'error_m':None,'reference_position_m':None})
    (output/'trajectory.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    with (output/'trajectory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['frame','pts_s','manual_visibility','state','reason','stop_suggested','error_m'])
        writer.writeheader()
        for r in rows:
            writer.writerow({'frame':r['frame_index_zero_based'],'pts_s':r['pts_s'],
                'manual_visibility':r['rgb_visibility_manual'],'state':r['result']['state'],
                'reason':r['result']['reason'],'stop_suggested':r['result']['stop_suggested'],'error_m':''})
    selected=[809,902,903,976,977,978,1080]
    cap=cv2.VideoCapture(str(video))
    sheet=Image.new('RGB',(1100,880),'#192432')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for j,index in enumerate(selected):
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,bgr=cap.read()
        actual=round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
        if not ok or actual!=index:raise ValueError('视频解码未返回请求的原帧')
        picture=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        picture.thumbnail((250,365))
        x,y=15+(j%4)*275,35+(j//4)*435
        sheet.paste(picture,(x,y))
        picture.save(output/f'frame-{index:04d}.jpg')
        draw.text((x,y-25),f'{index} / {float(frames[index]["best_effort_timestamp_time"]):.3f}s',font=font,fill='white')
        draw.text((x,y+370),annotations.get(index,'manual context frame'),font=font,fill='white')
    cap.release()
    sheet.save(output/'corridor_exit_reentry.jpg')
    summary={'data_kind':'real_phone_rgb_video_replay','source':str(video.resolve()),
        'source_sha256':source_sha,'video_time_base':'1/90000',
        'streams':[{k:s.get(k) for k in ('codec_type','codec_name','time_base','width','height')}
                   for s in probe['streams']],
        'reviewed_frame_range':[809,1080],'rows':len(rows),
        'first_fully_absent_frame':903,'last_fully_absent_frame':976,
        'uncertain_edge_frame':977,'first_clear_reentry_frame':978,
        'absence_to_reentry_s':float(frames[978]['best_effort_timestamp_time'])-float(frames[903]['best_effort_timestamp_time']),
        'position_errors_m':None,'metric_estimates':sum(r['result']['camera_relative_m'] is not None for r in rows),
        'memory_core_invoked':False,
        'unknown_outputs':sum(r['result']['state']=='unknown' for r in rows),
        'camera_or_human_test_started':False,'official_entry_modified':False,
        'body_width_assumption_m':.497,'body_depth_assumption_m':.245,'clearance_assumption_m':.05,
        'body_envelope_radius_m':math.hypot((.497+.1)/2,(.245+.1)/2),
        'camera_to_body_offset_m':None,'body_direction':None,
        'body_dimensions_basis':'既定单人开发档，仅计算占位半径，未获得本片身体位置或穿戴标定',
        'method_limits':'可见性来自人工原片核查，未运行椅子检测或重识别。无三维参考，未知输出仅验证缺输入门。',
        'core_sha256':hashlib.sha256(Path(__file__).with_name('memory.py').read_bytes()).hexdigest()}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();replay(a.video,a.out)
