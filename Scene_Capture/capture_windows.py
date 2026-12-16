"""D435i真实单帧点云预览与同源RGB-D录制。仅显式 --start 才启动取流。"""
import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

BASE = Path(__file__).resolve().parent


def intrinsics(profile):
    p = profile.as_video_stream_profile().get_intrinsics()
    return dict(width=p.width, height=p.height, fx=p.fx, fy=p.fy,
                ppx=p.ppx, ppy=p.ppy, model=str(p.model), coeffs=list(p.coeffs))


def devices():
    result = []
    for d in rs.context().query_devices():
        result.append({str(k): d.get_info(k) for k in
                       [rs.camera_info.name, rs.camera_info.serial_number,
                        rs.camera_info.usb_type_descriptor] if d.supports(k)})
    return result


def render_points(vertices, uv, rgb, angle):
    """仅投影本帧实测点；空洞保持黑色，不补全未知表面。"""
    good = np.isfinite(vertices).all(1) & (vertices[:, 2] > .1)
    good &= np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < 1).all(1)
    v, t = vertices[good], uv[good]
    out = np.zeros((480, 640, 3), np.uint8)
    if not len(v):
        return out
    color = rgb[(t[:, 1]*rgb.shape[0]).astype(int), (t[:, 0]*rgb.shape[1]).astype(int)]
    pivot = np.array([0, 0, np.median(v[:, 2])])
    rotation = cv2.Rodrigues(np.array([0., angle, 0.]))[0]
    v = (v-pivot)@rotation.T+pivot
    good = v[:, 2] > .05
    v, color = v[good], color[good]
    xy = np.round(v[:, :2]/v[:, 2, None]*450+[320,240]).astype(int)
    good = (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 480)
    xy, v, color = xy[good], v[good], color[good]
    order = np.argsort(v[:, 2])[::-1]
    out[xy[order, 1], xy[order, 0]] = color[order]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args()
    found = devices()
    print(json.dumps(found, ensure_ascii=False), flush=True)
    if not args.start:
        print('只读枚举完成；没有启动相机。')
        return
    if len(found) != 1:
        raise RuntimeError('请只连接一台 RealSense，再明确启动本轮测试。')
    if not 1 <= args.seconds <= 180:
        raise ValueError('单轮采集时长需为1至180秒。')
    if shutil.disk_usage(BASE).free < 4*1024**3:
        raise RuntimeError('采集目录所在盘需至少4 GiB可用空间。')
    folder = BASE/'captures'/datetime.now().strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'rgb').mkdir(); (folder/'depth').mkdir()
    config, pipeline = rs.config(), rs.pipeline()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    config.enable_record_to_file(str(folder/'source.db3'))
    state = {'angle': 0., 'drag': None}
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state['drag'] = x
        elif event == cv2.EVENT_LBUTTONUP:
            state['drag'] = None
        elif event == cv2.EVENT_MOUSEMOVE and state['drag'] is not None:
            state['angle'] = float(np.clip(state['angle']+(x-state['drag'])*.004, -.8, .8))
            state['drag'] = x
    started = False
    screen_process = None
    screen_log = None
    preview_writer = None
    records, metrics = [], []
    meta = {'status': 'starting', 'devices': found, 'created_local': datetime.now().astimezone().isoformat(),
            'scope': '真实单帧深度点云；尚未跨帧融合。高斯待离线重建。', 'requested_seconds': args.seconds}
    try:
        profile = pipeline.start(config); started = True
        depth_profile = profile.get_stream(rs.stream.depth)
        color_profile = profile.get_stream(rs.stream.color)
        ext = depth_profile.get_extrinsics_to(color_profile)
        meta.update(depth=intrinsics(depth_profile), color=intrinsics(color_profile),
                    depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale(),
                    depth_to_color={'rotation': list(ext.rotation), 'translation': list(ext.translation)})
        pc = rs.pointcloud()
        win = 'LIVE RGB | REAL DEPTH POINT CLOUD - drag to rotate; R reset; Q stop'
        cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1280, 520)
        cv2.setMouseCallback(win, mouse)
        start = time.monotonic(); last_save = -1.; count = 0
        while time.monotonic()-start < args.seconds:
            tick = time.perf_counter()
            frames = pipeline.wait_for_frames(5000)
            depth, color = frames.get_depth_frame(), frames.get_color_frame()
            if not depth or not color:
                continue
            elapsed = time.monotonic()-start
            rgb = np.asanyarray(color.get_data())
            raw = np.asanyarray(depth.get_data())
            pc.map_to(color); points = pc.calculate(depth)
            v = np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1,3)
            uv = np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1,2)
            cloud = render_points(v[::2], uv[::2], rgb, state['angle'])
            panel = np.hstack([rgb, cloud])
            cv2.putText(panel, f'LIVE {elapsed:.1f}s / {args.seconds}s | valid depth {np.mean(raw>0):.1%} | Q stop',
                        (12,30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
            cv2.imshow(win, panel)
            if preview_writer is None:
                cv2.waitKey(1)
                preview_writer = cv2.VideoWriter(str(folder/'preview_frames.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),15,(1280,480))
                if not preview_writer.isOpened():
                    raise RuntimeError('预览视频编码器无法打开')
                screen_log = (folder/'screen_recording.log').open('w',encoding='utf8')
                # 仅录制本轮预览窗口；不录桌面上其他应用。
                screen_process = subprocess.Popen(['ffmpeg','-y','-hide_banner','-loglevel','warning',
                    '-f','gdigrab','-framerate','15','-i','title='+win,'-t',str(args.seconds),
                    '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-preset','ultrafast',
                    '-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'window_recording.mp4')],
                    stdin=subprocess.PIPE,stdout=screen_log,stderr=screen_log,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                print('已出图，开始录制窗口：'+str(folder),flush=True)
            preview_writer.write(panel)
            if elapsed-last_save >= .5:
                key = f'f{count:05d}'
                if not cv2.imwrite(str(folder/'rgb'/f'{key}.png'),rgb):
                    raise IOError('彩色图保存失败')
                if not cv2.imwrite(str(folder/'depth'/f'{key}.png'),raw):
                    raise IOError('深度图保存失败')
                records.append({'id':key,'elapsed_s':elapsed,'depth_frame':depth.get_frame_number(),
                                'rgb_frame':color.get_frame_number(),'depth_timestamp_ms':depth.get_timestamp(),
                                'rgb_timestamp_ms':color.get_timestamp(),'depth_clock':str(depth.get_frame_timestamp_domain()),
                                'rgb_clock':str(color.get_frame_timestamp_domain()),'valid_depth_fraction':float(np.mean(raw>0))})
                if count == 0:
                    np.savez_compressed(folder/'first_points.npz',xyz=v,uv=uv)
                    points.export_to_ply(str(folder/'first_frame.ply'),color)
                    cv2.imwrite(str(folder/'first_preview.jpg'),panel)
                count += 1; last_save = elapsed
            metrics.append((time.perf_counter()-tick)*1000)
            key = cv2.waitKey(1)&255
            if key in (27, ord('q')) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                meta['stop_reason'] = 'user'; break
            if key == ord('r'):
                state['angle'] = 0.
        meta.update(status='recorded_not_reconstructed', elapsed_s=time.monotonic()-start)
    except Exception as e:
        meta.update(status='failed', error=str(e))
        raise
    finally:
        if screen_process is not None:
            if screen_process.poll() is None:
                try:
                    screen_process.communicate(b'q',timeout=15)
                except subprocess.TimeoutExpired:
                    screen_process.kill()
                    screen_process.wait()
            meta['screen_recording_exit_code'] = screen_process.returncode
        if screen_log is not None:
            screen_log.close()
        if preview_writer is not None:
            preview_writer.release()
        if started:
            pipeline.stop()
        cv2.destroyAllWindows()
        meta['samples'] = records
        meta['preview_loop_ms'] = {'median':float(np.median(metrics)),'p95':float(np.percentile(metrics,95))} if metrics else None
        (folder/'capture.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
        print('本轮结果：'+str(folder),flush=True)


if __name__ == '__main__':
    main()
