"""现场中文准备固定机位配置；不启流，采集命令由现场人员另行执行。"""

import argparse
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import shlex
import tempfile

from capture import load_setup


DEFAULT_SETUP = Path('/home/mylin/Downloads/peizhi/spatial_check/setup.json')
DEFAULT_RESULTS = Path('/home/mylin/Desktop/Eyes/spatial_check/results')
DEFAULT_SDK = Path('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581')


class Cancelled(Exception):
    """操作员主动取消本次准备。"""


def required(read, label):
    while True:
        value = read(f'{label}（输入 q 取消）：').strip()
        if value.lower() == 'q' or value == '取消':
            raise Cancelled('操作员取消')
        if value:
            return value
        print('此项必填，尚未写入配置。')


def measured_height(read):
    while True:
        raw = required(read, '量具实测镜头中心离地高度，单位厘米')
        try:
            value = Decimal(raw)
            meters = float(value / 100) if value.is_finite() and value > 0 else None
        except (InvalidOperation, OverflowError, ArithmeticError):
            meters = None
        if meters is not None and math.isfinite(meters) and meters > 0:
            print(f'已核对：输入 {raw} 厘米 = 配置记录 {meters} 米。')
            return meters
        print('请输入换算成米后仍为有限正数的厘米数；下溢为0或上溢无穷均无效。')


def prepare(setup_out, results_root, sdk_root, capture_script, *, read=input):
    """收齐输入后同目录临时写入，硬链接独占发布；同名文件从不覆盖。"""
    if setup_out.exists():
        raise FileExistsError(f'配置已存在，未覆盖：{setup_out}')
    if not capture_script.is_file():
        raise FileNotFoundError(f'发布目录缺capture.py：{capture_script}')
    template = json.loads(Path(__file__).with_name('setup_template.json').read_text(encoding='utf-8'))
    operator = required(read, '操作员代号')
    ruler_instrument = required(read, '本轮实测使用的量具（高度与通道净宽）')
    height_m = measured_height(read)
    orientation = required(read, '镜头朝向及固定前向标记')
    fixation = required(read, '相机固定方式和支架状态')
    floor_surface = required(read, '空地参考的地面情况')
    chair_setup = required(read, '两椅与后方阻挡物的摆放说明')
    forward = required(read, '本轮指定前进方向的现场标记')
    height_source = f'现场{operator}使用{ruler_instrument}量得镜头中心高度'
    scene_source = f'现场{operator}记录地面、两椅及前向标记'
    ruler_source = f'现场{operator}使用{ruler_instrument}记录各段净宽'
    template['camera_mount'].update(source=f'{height_source}；朝向与固定由{operator}现场记录',
                                    height_m=height_m, orientation=orientation,
                                    fixation=fixation, height_source=height_source,
                                    orientation_source=f'现场{operator}填写',
                                    fixation_source=f'现场{operator}填写')
    template['ruler'].update(source=ruler_source, instrument=ruler_instrument, unit='m')
    template['scene'].update(source=scene_source, floor_surface=floor_surface,
                             chair_setup=chair_setup, fixed_forward=forward)
    template['operator'].update(source='现场操作员填写', name_or_code=operator)
    # 人体各项继续为null和待实测，不把现场安装高度冒充人体高度。
    setup_out.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.setup-pending-', suffix='.json', dir=setup_out.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(template, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        load_setup(Path(temporary))
        os.link(temporary, setup_out)  # 同目录创建新名字；存在则失败，不覆盖原配置。
    finally:
        Path(temporary).unlink(missing_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    capture_dir = results_root / f'spatial_capture_{stamp}'
    return ('PYTHONPATH=' + shlex.quote(str(sdk_root))
            + ' python3 -B ' + shlex.quote(str(capture_script))
            + ' --start --setup ' + shlex.quote(str(setup_out))
            + ' --out ' + shlex.quote(str(capture_dir)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup-out', type=Path, default=DEFAULT_SETUP,
                        help='固定配置路径；已有文件不覆盖')
    parser.add_argument('--results-root', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--sdk-root', type=Path, default=DEFAULT_SDK)
    args = parser.parse_args()
    try:
        command = prepare(args.setup_out, args.results_root, args.sdk_root,
                          Path(__file__).resolve().with_name('capture.py'))
    except (Cancelled, EOFError, KeyboardInterrupt) as error:
        print(f'准备已取消：{error or "输入结束"}；未发布配置。')
        return 2
    except (ValueError, OSError) as error:
        print(f'准备失败：{error}；未覆盖原配置。')
        return 1
    print(f'配置已保存：{args.setup_out}')
    print('本程序没有启流。现场决定开始采集时，另行复制以下一整行运行：')
    print(command)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
