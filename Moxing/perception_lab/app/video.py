"""顺序评测不丢帧；真实节奏回放只保留最新帧，显示/录制走独立有界队列。"""
import argparse
import json
import queue
import threading
import time
import math
import uuid
import sys
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFont

from metrics import summarize_latency
from runtime import ROOT, Segmentor, imwrite, overlay
from resources import ResourceMonitor
from video_lifecycle_v1 import VideoLifecycle

_candidate_startup = None


def candidate_state(state, **details):
    """只记录文件候选的生命周期；就绪不代表识别或空间能力验收。"""
    if _candidate_startup is None:
        return
    row = {"state": state, "elapsed_ms": (time.monotonic_ns() - _candidate_startup["started_ns"]) / 1e6,
           **details}
    _candidate_startup["events"].append(row)
    record = {"run_id": _candidate_startup["run_id"], "current_state": state,
              "scope": "local_file_replay", "quality_accepted": False,
              "distance_available": False, "passability_available": False,
              "events": _candidate_startup["events"],
              "replay_ready": state == "replay_ready",
              "output_available": state == "replay_ready", **details}
    path = _candidate_startup["path"]
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"candidate_state": state, **details}, ensure_ascii=False), flush=True)


def annotate(image, lines, width=1280):
    scale = min(1.0, width/image.shape[1])
    image = cv2.resize(image, None, fx=scale, fy=scale)
    canvas = Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
    draw.rectangle((0,0,canvas.width,26*len(lines)+8), fill=(15,20,28))
    for i,line in enumerate(lines):
        draw.text((8,4+26*i),line,font=font,fill=(245,245,245))
    return cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--model",choices=["yolo","pidnet"],default="yolo")
    p.add_argument("--size",type=int,default=960)
    p.add_argument("--precision",choices=["fp16","fp32"],default="fp16")
    p.add_argument("--backend",choices=["torch","ort"],default="torch")
    p.add_argument("--mode",choices=["sequential","realtime"],default="realtime")
    p.add_argument("--seconds",type=float,default=0)
    p.add_argument("--show",action="store_true")
    p.add_argument("--record",action="store_true")
    p.add_argument("--save-masks",action="store_true")
    p.add_argument("--loop",action="store_true")
    p.add_argument("--test-delay-ms",type=float,default=0)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--profile", choices=["e10-dev"])
    p.add_argument("--start-seconds", type=float, default=0)
    p.add_argument("--duration-seconds", type=float)
    p.add_argument("--diagnostics", choices=["full", "sampled"], default="full")
    p.add_argument("--postprocess", choices=["opencv", "cuda"], default="opencv")
    p.add_argument("--warmup-frames", type=int)
    return p.parse_args(argv)


def run_video(args, lifecycle, result_feed=None):
    candidate = args.profile == "e10-dev"
    if candidate:
        from e10_candidate_runtime_v1 import Semantic10E, validate_options, decoder_timestamp, sha
        from perception_result_v1 import result_record, DiagnosticSampler
        validate_options(args)
        if args.warmup_frames not in (None, 0, 1):
            raise ValueError("e10-dev本阶段最多一次预热")
        if args.save_masks and args.diagnostics == "sampled":
            raise ValueError("全量存mask请用--diagnostics full，不与sampled混用")
        if args.start_seconds < 0 or (args.duration_seconds is not None and args.duration_seconds <= 0):
            raise ValueError("回放起点须非负、时段须为正")
    elif args.diagnostics != "full" or args.postprocess != "opencv" or args.warmup_frames is not None:
        raise ValueError("新诊断/恢复选项仅用于显式e10-dev")
    elif args.start_seconds != 0 or args.duration_seconds is not None:
        raise ValueError("时段参数当前仅用于显式e10-dev；旧默认入口不改变")
    if args.save_masks and args.mode != "sequential" and not candidate:
        raise ValueError("逐帧类别存档使用sequential，实时模式用有界显示/录制队列")
    if args.test_delay_ms < 0:
        raise ValueError("测试延迟不能为负")
    run_id = lifecycle.run_id
    if candidate:
        lifecycle.phase("opening_file")
    cap = cv2.VideoCapture(str(args.source))
    lifecycle.own("video_capture", cap.release)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count <= 0:
        raise ValueError("视频缺少有效帧率或长度")
    monitor = lifecycle.monitor(ResourceMonitor, args.out/"resource_samples.jsonl")
    if candidate:
        lifecycle.phase("loading_model")
    model = Semantic10E(postprocess=args.postprocess) if candidate else Segmentor(args.model,args.size,args.precision,args.backend)
    ok,first = cap.read()
    if not ok:
        raise ValueError("视频没有可解码首帧")
    # 新候选不重复12次旧基准预热，首个真实结果单独保留冷次耗时。
    warmup_count = (0 if args.warmup_frames is None else args.warmup_frames) if candidate else 12
    warmup_started = time.perf_counter()
    if candidate and warmup_count:
        lifecycle.phase("warming_up", warmup_forwards=warmup_count, image_hw=list(first.shape[:2]))
    for _ in range(warmup_count):
        model.infer(first)
    warmup_ms = (time.perf_counter() - warmup_started) * 1000
    seek_ok = cap.set(cv2.CAP_PROP_POS_MSEC, args.start_seconds*1000) if candidate else cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    source_digest = sha(args.source) if candidate else None
    source_meta = {"source_id": source_digest[:16], "sha256": source_digest, "path": str(args.source.resolve()), "kind": "local_video_replay"} if candidate else None
    sampler = DiagnosticSampler(args.diagnostics) if candidate else None
    diagnostic_count = 0
    protocol_file = lifecycle.file((args.out / "perception_results.jsonl").open("w", encoding="utf-8"), "protocol_log") if candidate else None
    decoded_pts = []
    invalid_pts_count = 0
    torch.cuda.reset_peak_memory_stats()
    incoming, rendered = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    stop, source_done = lifecycle.stop, threading.Event()
    processing_done = threading.Event()
    stats = {"presented":0,"dropped_input":0,"dropped_display":0,"displayed":0,
             "expired":0,"decoded":0}
    errors = lifecycle.errors
    display_file = lifecycle.file((args.out/"display.jsonl").open("w",encoding="utf-8"), "display_log")
    if args.show:
        lifecycle.own("display_windows", cv2.destroyAllWindows)
    if candidate:
        lifecycle.phase("replay_ready", warmup_forwards=warmup_count, warmup_ms=warmup_ms,
                        message="本地回放通路就绪；质量、距离和通行尚未验收")
    start = time.perf_counter()

    def offer(q,item,key):
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
                stats[key] += 1
            except queue.Empty:
                pass
            q.put_nowait(item)

    def producer():
        try:
            global_index = 0
            previous_pts = None
            first_pts = None
            segment_decoded = 0
            while not stop.is_set():
                index = global_index if candidate else global_index % count
                if not candidate and index == 0 and global_index:
                    if not args.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
                decode_start = time.perf_counter()
                ok, image = cap.read()
                decoded = time.perf_counter()
                if not ok:
                    # read=False在已知文件末尾是EOF，提前解码中断则是真实错误。
                    position = cap.get(cv2.CAP_PROP_POS_FRAMES)
                    if position < count-1:
                        raise RuntimeError(f"视频提前解码失败：position={position}, total={count}")
                    lifecycle.end_reason = "end_of_file"
                    break
                stats["decoded"] += 1
                context = None
                if candidate:
                    context = decoder_timestamp(cap, previous_pts)
                    pts = context["source_pts_seconds"]
                    if context["source_pts_valid"]:
                        previous_pts = pts
                        if pts < args.start_seconds:
                            continue
                        if args.duration_seconds is not None and pts >= args.start_seconds+args.duration_seconds:
                            lifecycle.end_reason = "requested_source_interval_completed"
                            break
                        if first_pts is None:
                            first_pts = pts
                        due = start + pts-first_pts
                        decoded_pts.append(pts)
                        context["replay_schedule_source"] = "decoder_presentation_timestamp"
                    else:
                        # 仅回放调度允许名义帧率估计；源PTS仍保持null。
                        due = start + global_index/fps
                        context["estimated_timestamp_s"] = args.start_seconds+segment_decoded/fps
                        context["replay_schedule_source"] = "nominal_fps_estimate_only"
                        context["reason"] = "decoder_timestamp_missing_or_nonmonotonic"
                    if not context["source_pts_valid"] and args.duration_seconds is not None and segment_decoded >= math.ceil(args.duration_seconds*fps)+1:
                        break
                    segment_decoded += 1
                else:
                    due = start + global_index/fps
                if args.seconds and due-start >= args.seconds:
                    lifecycle.end_reason = "requested_duration_completed"
                    break
                if args.mode == "realtime":
                    stop.wait(max(0,due-time.perf_counter()))
                if stop.is_set():
                    break
                presented = time.perf_counter()
                if candidate:
                    context["received_monotonic_ns"] = time.monotonic_ns()
                    context["receive_point"] = "replay_presentation_after_schedule_wait;not_exposure"
                item = (global_index,index,image,presented,due,(decoded-decode_start)*1000,context)
                if args.mode == "realtime":
                    offer(incoming,item,"dropped_input")
                else:
                    while not stop.is_set():
                        try:
                            incoming.put(item,timeout=.1)
                            break
                        except queue.Full:
                            pass
                stats["presented"] += 1
                global_index += 1
        except Exception as error:
            lifecycle.fail("producer", error)
        finally:
            source_done.set()

    def consumer():
        writer = None
        try:
            while not stop.is_set():
                try:
                    image, row, mask = rendered.get(timeout=.1)
                except queue.Empty:
                    if processing_done.is_set():
                        break
                    continue
                if stop.is_set():
                    break
                now = time.perf_counter()
                age = (now-row["presented_clock"])*1000
                if args.mode == "realtime":
                    age = max(age,(now-row["due_clock"])*1000)
                lines = [model.label,
                         f"{args.backend} {args.precision} | 输入{row['transform']['tensor_hw']} | 第{row['frame']}帧",
                         (f"媒体PTS {row['source_pts_seconds']}s | 处理 {row['pipeline_ms']:.1f}ms | 接收后时效 {age:.1f}ms" if candidate else f"结果时间 {row['source_pts_seconds']:.3f}s | 处理 {row['pipeline_ms']:.1f}ms | 呈现后时效 {age:.1f}ms"),
                         f"输入丢帧 {stats['dropped_input']} | 显示丢帧 {stats['dropped_display']} | 距离/通行/规划：未验证"]
                shown = annotate(overlay(image,mask,colors=model.colors if candidate else None) if age <= 300 else image,
                                 lines + (["e10开发：预览按源名义fps编码，丢帧时可能加速；非曝光时刻"] if candidate else []) + (["结果已过期，隐藏分割"] if age >300 else []))
                ready_age = (time.perf_counter()-row["presented_clock"])*1000
                if ready_age > 300 and age <=300:
                    shown = annotate(image,lines+["绘制后结果已过期，隐藏分割"])
                render_finished = time.perf_counter()
                encode_started = render_finished
                if stop.is_set():
                    break
                if args.record and writer is None:
                    writer = cv2.VideoWriter(str(args.out/"processed.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps,(shown.shape[1],shown.shape[0]))
                    lifecycle.own("video_writer", writer.release)
                    if not writer.isOpened():
                        raise RuntimeError("无法打开本run的视频编码器")
                if writer is not None:
                    writer.write(shown)
                encode_finished = time.perf_counter()
                if args.show:
                    cv2.imshow("Perception Lab",shown)
                    if cv2.waitKey(1)&255 in [27,ord("q")]:
                        lifecycle.request_stop("user_key_Q_or_Esc")
                        break
                display_record = {"frame":row["frame"],"display_age_ms":age,
                                  "display_record_ms":(time.perf_counter()-now)*1000}
                if candidate:
                    display_record.update(render_ms=(render_finished-now)*1000,
                        encode_ms=(encode_finished-encode_started)*1000,
                        display_age_post_render_ms=(render_finished-row["presented_clock"])*1000,
                        overlay_hidden=bool(age > 300 or ready_age > 300))
                display_file.write(json.dumps(display_record)+"\n")
                stats["displayed"] += 1
        except Exception as error:
            lifecycle.fail("consumer", error)

    producer_thread = lifecycle.thread(threading.Thread(target=producer,name="video-producer",daemon=True))
    renderer = lifecycle.thread(threading.Thread(target=consumer,name="video-consumer",daemon=True)) if args.show or args.record else None
    producer_thread.start()
    if renderer:
        renderer.start()
    rows, resource_rows = deque(maxlen=1000), []
    processed = 0
    process = psutil.Process()
    try:
        with (args.out/"frames.jsonl").open("w",encoding="utf-8") as f:
            while not stop.is_set() and (not source_done.is_set() or not incoming.empty()):
                try:
                    global_index,index,image,presented,due,decode_ms,context = incoming.get(timeout=.1)
                except queue.Empty:
                    continue
                received = time.perf_counter()
                if args.test_delay_ms:
                    # 显式故障注入仅验证过期隐藏与丢帧，不作为正常速度数据。
                    stop.wait(args.test_delay_ms/1000)
                if stop.is_set():
                    break
                received_ns = time.monotonic_ns() if candidate else None
                if candidate:
                    lifecycle.last_frame = {"model": model, "source": source_meta, "frame_id": global_index,
                        "received_ns": context["received_monotonic_ns"], "timestamp": context,
                        "transform": {"original_hw": list(image.shape[:2])}}
                try:
                    mask,timing,transform = model.infer(image)
                except Exception as error:
                    lifecycle.fail("inference", error)
                    break
                if stop.is_set():
                    break
                completed_ns = time.monotonic_ns() if candidate else None
                completed = time.perf_counter()
                age = (completed-presented)*1000
                scheduled_age = (completed-due)*1000 if args.mode == "realtime" else None
                expired = max(age,scheduled_age or 0)>300
                row = {"frame":global_index,"source_frame":index,"source_pts_seconds":context["source_pts_seconds"] if candidate else index/fps,
                       "elapsed_seconds":completed-start,"presented_clock":presented,"due_clock":due,
                       "presentation_lateness_ms":max(0,(presented-due)*1000),
                       "queue_ms":(received-presented)*1000,"result_age_ms":age,
                       "scheduled_age_ms":scheduled_age,
                       "expired":expired,"decode_ms":decode_ms,**timing,"transform":transform}
                row["injected_test_delay_ms"] = args.test_delay_ms
                save_started = time.perf_counter()
                with lifecycle.lock:
                    if stop.is_set():
                        break
                    collected = sampler.collect(completed_ns) if candidate else bool(args.save_masks)
                    mask_path = None
                    if collected:
                        mask_path = args.out/"masks"/f"{global_index:06}.png"
                        imwrite(mask_path,mask)
                    if candidate:
                        result = result_record(model, source_meta, run_id, global_index, context["received_monotonic_ns"],
                            completed_ns, context, timing, transform, mask, f"masks/{global_index:06}.png" if collected else None,
                            mask_file_sha256=sha(mask_path) if collected else None, expired=expired,
                            processing_received_ns=received_ns, diagnostics_collected=collected)
                        protocol_file.write(json.dumps(result, ensure_ascii=False)+"\n")
                        if result_feed is not None:
                            result_feed.publish(result, mask)
                        row["decoder_timestamp"] = context
                        row["profile"] = "e10-dev"
                        row["quality_accepted"] = False
                        row["diagnostics_collected"] = collected
                        row["diagnostic_completed_ns"] = completed_ns if collected else None
                        diagnostic_count += int(collected)
                    if candidate:
                        row["save_protocol_ms"] = (time.perf_counter()-save_started)*1000
                        row["pipeline_plus_save_ms"] = row["pipeline_ms"]+row["save_protocol_ms"]
                    f.write(json.dumps(row)+"\n")
                    # 只统计已提交的结果，故障与发布之间的竞争不能虚增处理数。
                    rows.append(row)
                    processed += 1
                    stats["expired"] += int(expired)
                    if renderer:
                        offer(rendered,(image,row,mask),"dropped_display")
                    if processed==1 and (not candidate or args.diagnostics == "full"):
                        imwrite(args.out/"first_mask.png",mask)
                        imwrite(args.out/"first_overlay.jpg",overlay(image,mask,colors=model.colors if candidate else None))
                if not resource_rows or completed-start-resource_rows[-1]["elapsed_seconds"]>=5:
                    resource_rows.append({"elapsed_seconds":completed-start,"rss_bytes":process.memory_info().rss,
                                          "cuda_allocated":torch.cuda.memory_allocated(),
                                          "cuda_reserved":torch.cuda.memory_reserved()})
                    (args.out/"progress.json").write_text(json.dumps({"frames":processed,"stats":stats,
                                                                     "resource":resource_rows[-1]}))
                if args.seconds and completed-start>=args.seconds:
                    lifecycle.end_reason = "requested_duration_completed"
                    stop.set()
                    break
    except KeyboardInterrupt:
        lifecycle.request_stop("user_keyboard_interrupt")
        raise
    except Exception as error:
        lifecycle.fail("replay_processing", error)
        raise
    finally:
        processing_done.set()
        lifecycle.shutdown()
    duration = time.perf_counter()-start
    # 长测期间逐帧日志直接落盘，只保留固定队列；退出后再汇总完整分布。
    all_rows = [json.loads(line) for line in (args.out/"frames.jsonl").read_text().splitlines()]
    summary = {"config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
               "source_fps":fps,"source_frames":count,"duration_seconds":duration,
               "processed":processed,"new_results_per_second":processed/duration,
               "fresh_results_per_second":(processed-stats["expired"])/duration,
               "stats":stats,"errors":errors,"latency":summarize_latency(all_rows) if all_rows else {},
               "peak_rss_bytes":max((r["rss_bytes"] for r in resource_rows),default=None),
               "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
               "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
               "resources":resource_rows,
               "first_minute":summarize_latency([r for r in all_rows if r["elapsed_seconds"]<=60]) if all_rows else {},
               "last_minute":summarize_latency([r for r in rows if r["elapsed_seconds"]>=max(0,duration-61)]) if all_rows else {}}
    if candidate:
        source_times = [r["source_pts_seconds"] for r in all_rows if r["source_pts_seconds"] is not None]
        summary.update(profile="e10-dev", model=model.info, run_id=run_id, source=source_meta,
            source_pts_range_decoded=[min(decoded_pts), max(decoded_pts)] if decoded_pts else None,
            source_pts_range_processed=[min(source_times), max(source_times)] if source_times else None,
            requested_source_interval=[args.start_seconds, args.start_seconds+args.duration_seconds] if args.duration_seconds is not None else None,
            seek_returned=bool(seek_ok), timestamp_source="decoder CAP_PROP_POS_MSEC after read; not exposure",
            null_source_timestamp_results=sum(r["source_pts_seconds"] is None for r in all_rows),
            preview_nominal_encoding_fps=fps, preview_may_be_accelerated=True, warmup_forwards=warmup_count,
            diagnostics=args.diagnostics, diagnostics_saved_masks=diagnostic_count,
            diagnostic_sampling_clock="run_host_completed_monotonic_ns", postprocess=args.postprocess,
            first_result_timing=all_rows[0] if all_rows else None, load_ms=model.load_ms, quality_accepted=False,
            warmup_ms=warmup_ms, startup_status_file="startup_status.json",
            depth_available=False, passability_available=False)
    if candidate:
        display_rows = [json.loads(line) for line in (args.out/"display.jsonl").read_text().splitlines()]
        summary["display_latency"] = summarize_latency(display_rows) if display_rows else {}
        summary["display_overlays_hidden"] = sum(r.get("overlay_hidden", False) for r in display_rows)
    resources = lifecycle.monitor_result or {}
    summary["resource_sampling"] = {k:v for k,v in resources.items() if k != "samples"}
    (args.out/"resources.json").write_text(json.dumps(resources))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if not processed and not lifecycle.stop_reason and not errors:
        lifecycle.fail("empty_replay", RuntimeError("本次文件时段没有成功处理结果"))
    print(json.dumps({"processed":processed,"seconds":duration,"stats":stats,"errors":errors}),flush=True)


def main(argv=None, result_feed=None):
    global _candidate_startup
    # 同进程再次调用也从空状态开始；已有输出目录绝不打开或覆盖。
    _candidate_startup = None
    args = parse_args(argv) if argv is not None else parse_args()
    if result_feed is not None and args.profile != "e10-dev":
        raise ValueError("内存感知接口目前仅支持显式e10-dev")
    args.out.mkdir(parents=True, exist_ok=False)
    candidate = args.profile == "e10-dev"
    run_id = args.out.name + "_" + uuid.uuid4().hex[:8]
    if candidate:
        _candidate_startup = {"path": args.out/"startup_status.json", "run_id": run_id,
                              "started_ns": time.monotonic_ns(), "events": []}
    if result_feed is not None:
        result_feed.begin_run(run_id)
    def state_writer(state, **details):
        # 在可能较慢的状态文件写入前，先让读取者失效，不等清理结束。
        if result_feed is not None:
            result_feed.lifecycle(state, details.get("reason"), run_id=run_id)
        if candidate:
            candidate_state(state, **details)
    lifecycle = VideoLifecycle(args.out, run_id, state_writer)
    try:
        run_video(args, lifecycle, result_feed=result_feed)
    except KeyboardInterrupt:
        lifecycle.request_stop("user_keyboard_interrupt")
    except Exception as error:
        lifecycle.fail(lifecycle.stage, error)
        (args.out/"error_traceback.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        code, terminal = lifecycle.finish()
        # 运行中失败追加无mask的协议error，不能让下游只看见最后一条valid。
        if candidate and lifecycle.errors and lifecycle.last_frame is not None:
            from perception_result_v1 import result_record
            frame = lifecycle.last_frame
            failed = result_record(**frame, run_id=run_id, completed_ns=time.monotonic_ns(), timing={},
                                   error=str(lifecycle.errors[-1]), diagnostics_collected=False)
            with (args.out/"perception_results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(failed, ensure_ascii=False)+"\n")
        summary_path = args.out/"summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        summary.update(lifecycle=terminal, exit_code=code, current_state=terminal["current_state"],
                       errors=lifecycle.errors, quality_accepted=False)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
