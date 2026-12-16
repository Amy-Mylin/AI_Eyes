"""将已审计的原深度输入/首发通路/实际TCP时钟与发布WAV排成证据短片。"""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x]


def build(source, run, audit_path, wav, output, assets=None):
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    original = source / 'frames.jsonl'
    if hashlib.sha256(original.read_bytes()).hexdigest() != audit['source_manifest_sha256']:
        raise ValueError('原图索引与独立审计不符')
    inputs = {r['seq']: r for r in read_rows(original)}
    measured = read_rows(run / 'frames.jsonl')
    stamps = [r['observed_ns'] for r in measured]
    first_seq = audit['joins'][0]['seq']
    first = next(r for r in measured if r['seq'] == first_seq)
    fact = first['fact_snapshot']
    bypass = fact['bypass']
    side = fact['authorization']['side']
    route = bypass[side]
    # 新版路径在锁定地面G中；只能使用同一次处理留下的实际T格坐标。
    task = first.get('task_snapshot') or inputs[first_seq]['task']
    grid = task['map_scope']
    receipts = audit['receipts']
    start_ns = next(r['occurred_mono_ms'] for r in receipts if r['state'] == 'started') * 1_000_000
    end_ns = next(r['occurred_mono_ms'] for r in receipts if r['state'] == 'completed') * 1_000_000
    base = stamps[0]
    duration = (max(end_ns, measured[-1]['finished_ns']) - base) / 1e9 + .6
    expected_wav = ('62fe97063d19d57d5b3e5d3ac035331697b1e97171d210f0f64480e9be092aad'
                    if side == 'right' else
                    '9e2c7276e9693a6a34f811f74dacf5c9a51899a43a41f0c42cf591f203f7111d')
    if hashlib.sha256(wav.read_bytes()).hexdigest() != expected_wav:
        raise ValueError('配音不是这次真实接收的发布缓存')
    audio_events = []
    if assets is not None:
        phrases = json.loads((assets / 'phrases.json').read_text(encoding='utf8'))
        paths = {text.strip(): assets / (key + '.wav') for key, text in phrases.items()}
        for event in audit.get('events', []):
            starts = [r for r in event['receipts'] if r['state'] == 'started']
            ends = [r for r in event['receipts'] if r['state'] in ('completed', 'cancelled', 'failed')]
            if not starts:
                continue
            if len(starts) != 1 or len(ends) != 1:
                raise ValueError('证据短片要求每个已起播事件都有唯一终态')
            path = paths[event['text'].strip()]
            with wave.open(str(path), 'rb') as f:
                wav_s = f.getnframes() / f.getframerate()
            begin_ns = starts[0]['occurred_mono_ms'] * 1_000_000
            finish_ns = ends[0]['occurred_mono_ms'] * 1_000_000
            if begin_ns < base or finish_ns <= begin_ns:
                raise ValueError('播声时间不在本轮证据范围')
            audio_events.append({'event_id': event['event_id'], 'text': event['text'],
                'path': str(path), 'start_ns': begin_ns, 'end_ns': finish_ns,
                'terminal': ends[0]['state'],
                'played_s': min(wav_s, (finish_ns-begin_ns)/1e9),
                'wav_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        if not audio_events:
            raise ValueError('缺少已审计起播事件')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise FileNotFoundError('ffmpeg')
    fonts = {n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', n) for n in (15, 18, 22, 29)}
    output.parent.mkdir(parents=True, exist_ok=True)
    silent = output.with_name(output.stem + '_video_only.mp4')
    fps = 24
    pipe = subprocess.Popen([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', str(fps),
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '21', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(silent)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cache = {}
    trace = []
    try:
        for i in range(math.ceil(duration * fps)):
            now = base + round(i / fps * 1e9)
            index = max(0, bisect_right(stamps, now) - 1)
            row = measured[index]
            src = inputs[row['seq']]
            if row['seq'] not in cache:
                path = source / src['png']
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha != row['png_sha256'] or sha != src['png_sha256']:
                    raise ValueError('当前输入原图不匹配')
                raw = np.asarray(Image.open(path), dtype=float)
                p = np.clip(raw * src['spec']['depth']['scale_m'] / 6., 0, 1)
                colors = np.stack((240 * (1-p), 175*(1-abs(2*p-1))+30, 230*p+20), axis=2).astype('uint8')
                colors[(raw == 0) | (raw == 65535)] = 0
                cache[row['seq']] = Image.fromarray(colors)
            image = Image.new('RGB', (1280, 720), (15, 23, 37))
            draw = ImageDraw.Draw(image)
            draw.text((24, 17), '原始深度 → 空间核验 → 主控 → TCP → 完整提示', (235, 241, 247), font=fonts[29])
            draw.text((25, 61), '软件验收：合成深度/位姿；真实TCP计时；音轨由同一缓存对齐（非现场录音）', (255, 206, 107), font=fonts[18])
            image.paste(cache[row['seq']], (24, 112))
            draw.text((25, 91), f"当前原始深度输入 #{row['seq']}  /  640×480 原Z16伪彩", (162, 183, 202), font=fonts[15])
            draw.text((25, 603), f"源文件 SHA {row['png_sha256'][:18]}    输入后 {i/fps:.2f}s", (162, 183, 202), font=fonts[15])

            map_x, map_y, map_h = 839, 111, 489
            scale = map_h / (grid['z_max_m'] - grid['z_min_m'])
            map_w = round((grid['x_max_m'] - grid['x_min_m']) * scale)
            draw.rectangle((map_x, map_y, map_x+map_w, map_y+map_h), fill=(54, 63, 77))
            def point(x, z):
                return (map_x + (grid['x_max_m']-x)*scale,
                        map_y + (grid['z_max_m']-z)*scale)
            if now >= first['finished_ns']:
                cell = grid['cell_m']
                for q in route['certificate']['swept_cells']:
                    x = grid['x_min_m'] + q['col']*cell
                    z = grid['z_min_m'] + q['row']*cell
                    a, b = point(x+cell,z+cell), point(x,z)
                    draw.rectangle((*a,*b), fill=(48, 127, 132))
                # 旧输入坐标不一定等于本轮G；新版只绘制实际task明确提供的障碍边界。
                ob = task.get('auto_obstacle') or {}
                if not first.get('task_snapshot'):
                    ob = inputs[first_seq].get('auto_obstacle') or ob
                if all(k in ob for k in ('x_min_m','x_max_m','z_near_m','z_far_m')):
                    a=point(ob['x_max_m'],ob['z_far_m']);b=point(ob['x_min_m'],ob['z_near_m'])
                    draw.rectangle((*a,*b), fill=(223, 104, 85))
                points = [point(*p) for p in route['path_center_xz_m']]
                if len(points) > 1:
                    draw.line(points, fill=(167, 239, 173), width=4)
                cx, cy = point(*bypass['start_center_xz_m'])
                rad = bypass['envelope']['effective_radius_m']*scale
                draw.ellipse((cx-rad,cy-rad,cx+rad,cy+rad), outline=(255,206,107), width=2)
                draw.ellipse((cx-3,cy-3,cx+3,cy+3), fill='white')
            draw.text((map_x, 91), f'首发依据：原帧{first_seq}的已核通路', (162,183,202), font=fonts[15])
            draw.text((705, 605), '青：该条已核通路  /  灰：此图不展示许可', (162,183,202), font=fonts[15])

            accepted = [j for j in audit['joins'] if j['transport_accept_ns'] <= now]
            audible = next((a for a in audio_events if a['start_ns'] <= now < a['end_ns']), None)
            if audible:
                audible_audit = next(e for e in audit['events']
                                     if e['event_id'] == audible['event_id'])
                accepted = [j for j in audible_audit['joins']
                            if j['transport_accept_ns'] <= now]
            if now < start_ns:
                state, text = '建立参考与核验空间', '完整通路确认后，主控发出一侧建议'
            elif now < end_ns:
                state, text = '正在播报 · 同一事件持续获得新依据', '前方有障碍，建议从右侧绕。' if side == 'right' else '前方有障碍，建议从左侧绕。'
            else:
                state, text = '已完整播完 · 同一事件保持安静', f"完整时长 {(end_ns-start_ns)/1e9:.3f} 秒；没有中途取消"
            if audible:
                text = audible['text']
                state = '实际回执正在播声'
            prior_audio = [a for a in audio_events if a['end_ns'] <= now]
            if audio_events and not audible and now < start_ns and prior_audio:
                last = prior_audio[-1]
                text = '起步停步提示已撤销，仍在核验通路' if last['terminal'] == 'cancelled' else '停步提示已完整播出，仍在核验通路'
                state = '完整/撤销按本轮实际回执列出'
            draw.rounded_rectangle((24, 636, 1256, 708), radius=10, fill=(30, 51, 70))
            draw.text((39, 641), text, (239,244,249), font=fonts[22])
            detail = f"{state}    首发{1 if accepted else 0}次 / 同ID续期{max(0,len(accepted)-1)}次"
            if accepted and now < end_ns:
                detail += f"    原证剩余 {max(0,(accepted[-1]['deadline_ns']-now)/1e6):.0f}ms"
            draw.text((39, 677), detail, (162,206,212), font=fonts[15])
            pipe.stdin.write(image.tobytes())
            trace.append({'time_s': i/fps, 'input_seq': row['seq'], 'accepted_updates': len(accepted)})
    finally:
        pipe.stdin.close()
        error = pipe.stderr.read().decode(errors='replace')
        code = pipe.wait()
    if code:
        raise RuntimeError(error)
    delay_ms = round((start_ns-base)/1e6)
    audio_args = []
    if audio_events:
        filters = []
        for n, event in enumerate(audio_events, 1):
            audio_args.extend(['-i', event['path']])
            delay = round((event['start_ns']-base)/1e6)
            filters.append(f'[{n}:a]atrim=duration={event["played_s"]},asetpts=PTS-STARTPTS,adelay={delay}:all=1[a{n}]')
        labels = ''.join(f'[a{n}]' for n in range(1, len(audio_events)+1))
        filters.append(f'{labels}amix=inputs={len(audio_events)}:normalize=0,apad[a]')
        audio_filter = ';'.join(filters)
    else:
        audio_args = ['-i', str(wav)]
        audio_filter = f'[1:a]adelay={delay_ms}:all=1,apad[a]'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(silent),
        *audio_args, '-filter_complex', audio_filter,
        '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
        '-t', str(duration), '-movflags', '+faststart', str(output)], check=True)
    metadata = {'source_manifest_sha256': audit['source_manifest_sha256'],
        'audit_sha256': hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        'wave_sha256': expected_wav, 'code_sha256': audit['code_sha256'],
        'not_live_or_wearable_acceptance': True, 'known_synthetic_pose': True,
        'map': f'原帧{first_seq}实际保存的首发几何依据，非后续未保存详细地图的重建',
        'duration_s': duration, 'wave_start_ms': delay_ms, 'audio_events': audio_events,
        'map_scope_from_actual_task': bool(first.get('task_snapshot')), 'timeline': trace,
        'video_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf8')
    return {'output': str(output.resolve()), 'seconds': duration}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for k in ('source','run','audit','wav','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--assets', type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.source,a.run,a.audit,a.wav,a.out,a.assets), ensure_ascii=False))
