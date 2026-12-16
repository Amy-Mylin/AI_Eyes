"""USB 摄像头实采桥接：只传真实画面，不伪造眼镜心跳、识别、导航或播放回执。"""

import argparse
import os
import time
import uuid

from dashboard_client import DashboardClient, utc_now


def main():
    parser = argparse.ArgumentParser(description="将本机摄像头真实画面接入微光大屏")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV 摄像头索引")
    parser.add_argument("--url", default="http://127.0.0.1:4317")
    parser.add_argument("--fps", type=float, default=5.0, help="大屏预览帧率，1到10")
    parser.add_argument("--share", action="store_true", help="明确允许把此摄像头画面展示在大屏")
    args = parser.parse_args()
    if not args.share:
        parser.error("确认允许展示摄像头画面后，请增加 --share")
    if not 1 <= args.fps <= 10:
        parser.error("--fps 需要在1到10之间")
    try:
        import cv2
    except ImportError:
        raise SystemExit("尚未安装 OpenCV，请先运行 python -m pip install -r adapters/requirements-camera.txt")

    session_id = "camera-" + uuid.uuid4().hex
    task_id = "preview-" + uuid.uuid4().hex
    token = os.environ.get("AI_EYES_INGEST_TOKEN")
    client = DashboardClient(session_id, "usb-camera-bridge", token, args.url) if token else DashboardClient.local(
        session_id, "usb-camera-bridge", base_url=args.url,
    )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("无法打开指定摄像头，请检查连接、占用与系统相机权限")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    try:
        client.start_session("USB摄像头实采预览", "live")
        client.event("task", {
            "taskId": task_id, "mode": "vision", "status": "active",
            "executor": "本机摄像头采集器", "title": "真实画面预览（尚未接入识别）",
        })
        print("真实摄像头预览已开始，Ctrl+C 停止。没有运行识别模型。")
        last_heartbeat = 0.0
        last_sent = 0.0
        index = 0
        while True:
            ok, frame = camera.read()
            captured_at = utc_now()
            if not ok:
                raise RuntimeError("摄像头读取失败，采集已停止")
            now = time.monotonic()
            if now - last_heartbeat >= 3.0:
                client.event("heartbeat", {
                    "role": "compute", "name": "本机摄像头采集器", "status": "ready",
                    "detail": "仅上传真实画面；不是AI眼镜在线确认，也未运行识别模型",
                })
                last_heartbeat = now
            if now - last_sent < 1.0 / args.fps:
                continue
            height, width = frame.shape[:2]
            if width > 1280:
                frame = cv2.resize(frame, (1280, round(height * 1280 / width)))
                height, width = frame.shape[:2]
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                continue
            index += 1
            try:
                client.frame(task_id, f"camera-{index}", encoded.tobytes(), width, height,
                             captured_at, display_allowed=True)
            except (OSError, RuntimeError) as error:
                # 预览失败丢弃旧帧；不积压历史画面，不影响以后接入的设备业务线程。
                print(f"预览上传失败，已丢弃此帧：{error}")
            last_sent = now
    except KeyboardInterrupt:
        print("采集已停止。")
    finally:
        camera.release()
        try:
            client.event("task", {
                "taskId": task_id, "mode": "vision", "status": "completed",
                "executor": "本机摄像头采集器", "title": "摄像头预览已停止",
            })
        except (OSError, RuntimeError):
            pass


if __name__ == "__main__":
    main()
