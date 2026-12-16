"""只把已保存的原深度、融合格和程序路径排成验收短片，不产生业务判断。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = {'未知': (58, 66, 79), '已观测': (58, 139, 143), '受阻': (224, 105, 86)}
BACKGROUND = (15, 23, 37)
WHITE = (229, 236, 244)
MUTED = (158, 177, 197)
YELLOW = (255, 206, 107)


def build(run_dir, output, *, fps=6, font_path=None):
    source = run_dir / 'frames.jsonl'
    rows = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines() if line]
    if not rows:
        raise ValueError('没有逐帧证据')
    fonts = [font_path, Path('C:/Windows/Fonts/msyh.ttc'),
             Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    selected = next((path for path in fonts if path and path.is_file()), None)
    if selected is None:
        raise FileNotFoundError('需要可用中文字体')
    title_font = ImageFont.truetype(str(selected), 29)
    text_font = ImageFont.truetype(str(selected), 19)
    small_font = ImageFont.truetype(str(selected), 15)
    encoder = shutil.which('ffmpeg')
    if not encoder:
        raise FileNotFoundError('ffmpeg未在当前PATH')
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [encoder, '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720',
        '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
        '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    scenes = []
    held_certificate = held_revoke = False
    try:
        for row in rows:
            image = Image.new('RGB', (1280, 720), BACKGROUND)
            draw = ImageDraw.Draw(image)
            draw.text((24, 18), '原始深度 → 空间检查 → 程序绕行候选', WHITE, font=title_font)
            draw.text((26, 60), '物理合成软件验证 · 关键证据帧停留讲解，非实时或佩戴验收', YELLOW, font=text_font)
            raw_path = run_dir / row['png']
            sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            if sha != row['png_sha256']:
                raise ValueError(f"原深度指纹不符：{row['png']}")
            raw = np.asarray(Image.open(raw_path), dtype=np.float64)
            metres = raw * row['spec']['depth']['scale_m']
            valid = (raw > 0) & (raw < 65535)
            p = np.clip(metres / 6, 0, 1)
            color = np.stack((240 * (1 - p), 175 * (1 - np.abs(2 * p - 1)) + 30,
                              230 * p + 20), axis=2).astype(np.uint8)
            color[~valid] = 0
            depth_image = Image.fromarray(color).resize((640, 480), Image.Resampling.NEAREST)
            image.paste(depth_image, (24, 115))
            draw.text((25, 91), '原始 Z16 深度（伪彩，仅用于看距离）', MUTED, font=small_font)
            draw.text((25, 608), f"原帧 {row['seq']}    PNG {sha[:16]}    近：橙 / 远：蓝 / 无返回：黑", MUTED, font=small_font)
            draw.text((25, 635), f"相机位置 x={row['camera_xz_m'][0]:.2f}m  z={row['camera_xz_m'][1]:.2f}m"
                      f"    转头 {row['yaw_deg']:.0f}° / 俯角 {row['pitch_deg']:.0f}°", MUTED, font=small_font)

            scope = row['task']['map_scope']
            grid = np.asarray(row['fused_grid'])
            rgb_grid = np.zeros((*grid.shape, 3), dtype=np.uint8)
            for key, value in PALETTE.items():
                rgb_grid[grid == key] = value
            # 任务x向左、z向前；上视图保持前在上，左在左。
            rgb_grid = np.flip(rgb_grid, axis=(0, 1))
            map_x, map_y, map_h = 838, 112, 508
            scale = map_h / (scope['z_max_m'] - scope['z_min_m'])
            map_w = round((scope['x_max_m'] - scope['x_min_m']) * scale)
            image.paste(Image.fromarray(rgb_grid).resize((map_w, map_h), Image.Resampling.NEAREST),
                        (map_x, map_y))
            def point(xz):
                return (map_x + (scope['x_max_m'] - xz[0]) * scale,
                        map_y + (scope['z_max_m'] - xz[1]) * scale)
            bypass = row['bypass']
            certified = []
            for side, color in [('left', (151, 236, 167)), ('right', (239, 213, 120))]:
                result = bypass.get(side) or {}
                if result.get('status') == 'certified_observed':
                    path = result.get('path_center_xz_m') or []
                    if len(path) >= 2:
                        draw.line([point(item) for item in path], fill=color, width=4)
                    certified.append('左' if side == 'left' else '右')
            px, py = point(row['camera_xz_m'])
            radius = (bypass.get('envelope') or {}).get('effective_radius_m', 0) * scale
            draw.ellipse((px - radius, py - radius, px + radius, py + radius),
                         outline=YELLOW, width=2)
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=WHITE)
            draw.text((map_x, 91), '原计算网格 + 程序生成路径', MUTED, font=small_font)
            for index, (label, color) in enumerate([('未确认', PALETTE['未知']),
                                                  ('已观测', PALETTE['已观测']),
                                                  ('受阻', PALETTE['受阻'])]):
                xx = 705 + index * 168
                draw.rectangle((xx, 644, xx + 15, 659), fill=color)
                draw.text((xx + 22, 640), label, MUTED, font=small_font)
            caption = ('空间候选：' + '、'.join(certified) + '侧四段有依据') if certified else '空间候选：仍缺通路依据'
            if bypass.get('revoke_previous') is True:
                caption = '原空间候选已撤销，不能沿用'
            draw.text((702, 674), caption, YELLOW if certified else WHITE, font=text_font)
            draw.text((25, 674), '箭头/路线来自本帧程序结果；空间候选本身不授权移动', MUTED, font=small_font)
            hold = 0
            if certified and not held_certificate:
                held_certificate = True
                hold = fps * 2
            elif held_certificate and bypass.get('revoke_previous') is True and not held_revoke:
                held_revoke = True
                hold = fps * 2
            for _ in range(hold + 1):
                pipe.stdin.write(image.tobytes())
                scenes.append({'source_seq': row['seq'], 'video_time_s': len(scenes) / fps,
                               'source_png_sha256': sha, 'certified_sides': certified,
                               'bypass_status': bypass.get('status'),
                               'revoke_previous': bypass.get('revoke_previous')})
    finally:
        pipe.stdin.close()
        error = pipe.stderr.read().decode('utf8', errors='replace')
        code = pipe.wait()
    if code:
        raise RuntimeError(error)
    result = {'mode': 'synthetic_raw_depth_result_visualization', 'silent': True,
        'not_live_or_wearable_acceptance': True, 'source_frames': len(rows),
        'frames': len(scenes), 'fps': fps,
        'source_jsonl_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'video_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'source': str(source.resolve()), 'scenes': scenes}
    output.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    return {'output': str(output.resolve()), 'source_frames': len(rows),
            'frames': len(scenes), 'seconds': len(scenes) / fps}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=6)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.run, args.out, fps=args.fps, font_path=args.font), ensure_ascii=False))
