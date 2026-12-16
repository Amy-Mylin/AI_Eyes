"""读取项目保存的 RealSense ROS2 录像，重放原采集程序实际处理的帧。"""
import json
import sqlite3
from pathlib import Path

import numpy as np
from navigation import Frame


def _recording_stream(db,topics,kind):
    prefix=next(name.rsplit('/',1)[0] for name in topics if name.endswith(kind+'_0/image/data'))
    data=list(db.execute('select id from messages where topic_id=? order by id',(topics[prefix+'/data'],)))
    meta=db.execute('select data from messages where topic_id=? order by id',(topics[prefix+'/metadata'],))
    result={}
    for index,(raw,) in enumerate(meta):
        if index>=len(data):raise ValueError('录像元数据多于图像消息')
        if index>=len(data):raise ValueError('录像元数据多于图像')
        item=dict(part.split('=',1) for part in raw[8:-1].decode().split(';') if '=' in part)
        number=int(item['Frame number'])
        clock='timestamp_domain.'+item.get('timestamp_domain','unknown').strip().lower().replace(' ','_')
        stamp=float(item['timestamp'])
        # 深度流启动时SDK编号1、2会在不同时间重新出现。按消息身份保留每一张，
        # 配对时用实际时间戳，仍在Frame中提供原始设备编号。
        mid=data[index][0]
        identity=number if kind=='Color' else mid
        if identity in result or not np.isfinite(stamp):raise ValueError('彩色帧号重复或源时间无效')
        result[identity]=(stamp,mid,clock,number)
    if len(result)!=len(data):raise ValueError('录像图像和元数据数量不符')
    return result


def recording_index(folder):
    database=(Path(folder)/'room_rgbd.db3').resolve()
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    try:
        topics={name:tid for tid,name in db.execute('select id,name from topics')}
        return _recording_stream(db,topics,'Color'),_recording_stream(db,topics,'Depth')
    finally:db.close()


def recorded_frames(folder,full=False,frame_ids=None,with_clock=False):
    folder = Path(folder)
    cal = json.loads((folder/"calibration.json").read_text())
    db = sqlite3.connect("file:"+str(folder/"room_rgbd.db3")+"?mode=ro",uri=True)
    try:
        topics = {name:tid for tid,name in db.execute("select id,name from topics")}
        rgb=_recording_stream(db,topics,'Color');depth=_recording_stream(db,topics,'Depth')
        depth_by_clock={}
        for clock in {info[2] for info in depth.values()}:
            rows=sorted((info for info in depth.values() if info[2]==clock),key=lambda info:info[0])
            depth_by_clock[clock]=([info[0] for info in rows],rows)
        def image(mid,kind,typ):
            blob=db.execute("select data from messages where id=?",(mid,)).fetchone()[0]
            k=cal[kind];shape=(k["height"],k["width"],3) if kind=="color" else (k["height"],k["width"])
            # 本项目 librealsense ROS2 Image 消息固定前缀52字节，尺寸需逐张验证。
            if len(blob)!=52+int(np.prod(shape))*np.dtype(typ).itemsize:
                raise ValueError("录像图像布局与标定不一致")
            return np.frombuffer(blob,typ,offset=52).reshape(shape).copy()
        rows=({'frame':number} for number in sorted(rgb)) if full else map(json.loads,(folder/"frames.jsonl").read_text().splitlines())
        for row in rows:
            n=int(row["frame"])
            if frame_ids is not None and n not in frame_ids:continue
            ts,mid,rgb_clock,_=rgb[n]
            if rgb_clock not in depth_by_clock:raise ValueError('没有与彩色同域的深度时间戳')
            import bisect
            dt,rows_for_clock=depth_by_clock[rgb_clock]
            at=bisect.bisect_left(dt,ts)
            nearest=min(range(max(0,at-1),min(len(dt),at+1)),key=lambda i:abs(dt[i]-ts))
            td,md,depth_clock,di=rows_for_clock[nearest]
            frame=Frame(folder.name,"replay","replay","rgbd",str(n),n,di,ts,td,
                rgb_clock if with_clock else "timestamp_domain.system_time",
                depth_clock if with_clock else "timestamp_domain.system_time",
                image(mid,"color",np.uint8),image(md,"depth","<u2"),cal)
            yield frame,({'original_rgb_ms':ts,'original_depth_ms':td,'gyro_rgb_clock':rgb_clock,
                          'depth_clock':depth_clock,'rgb_frame':n,'depth_frame':di,'rgb_message_id':mid,
                          'depth_message_id':md} if with_clock else [])
    finally:
        db.close()
