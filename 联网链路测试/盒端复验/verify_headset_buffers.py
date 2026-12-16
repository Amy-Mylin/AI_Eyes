"""用盒内独立声卡，核对转写忙碌时的收音和送音线程停顿时的实际输出。"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.signal import correlate

import check_headset_continuity
import check_media


def make_reference():
    # 不同时间段的音高不同，可从采到的波形找回每段的原始位置。
    rng = np.random.default_rng(7221)
    frequency = np.repeat(rng.integers(270, 1900, 100), 480)
    phase = np.cumsum(frequency * 2 * np.pi / 16000)
    return np.rint(8200 * np.sin(phase)).astype('<i2')


def offset_ms(reference, actual, sample):
    piece = reference[sample:sample + 1600].astype(float)
    correlation = correlate(actual, piece, mode='valid', method='fft')
    start = int(np.argmax(correlation))
    score = correlation[start] / max(1, np.linalg.norm(piece) * np.linalg.norm(actual[start:start+len(piece)]))
    if score < .90:
        raise AssertionError(f'无法可靠定位测试音，样点 {sample}，相关系数 {score:.3f}')
    return (start - sample) / 16


async def capture(media, target, stall):
    reference = make_reference()
    source = media.Media()
    source.routes = {'Audio/Source': target}
    original_pin = media.pin_node

    def pin_test_monitor(element, serial):
        original_pin(element, serial)
        if element.get_factory().get_name() == 'pipewiresrc':
            props = element.get_property('stream-properties')
            props.set_value('stream.capture.sink', True)
            element.set_property('stream-properties', props)

    async def inject():
        await asyncio.sleep(.24)
        proc = await asyncio.create_subprocess_exec(
            'pw-play', '--target', target, '--rate', '16000', '--channels', '1', '--format', 's16', '-',
            stdin=asyncio.subprocess.PIPE)
        try:
            await asyncio.wait_for(proc.communicate(reference.tobytes()), 7)
            assert proc.returncode == 0
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    raw = bytearray()
    with patch.object(media, 'pin_node', pin_test_monitor):
        frames = source.chunks()
        try:
            raw.extend(await asyncio.wait_for(anext(frames), 3))
            async with asyncio.TaskGroup() as group:
                group.create_task(inject())
                for block in range(45):
                    if block == 12:
                        await asyncio.sleep(stall)
                    raw.extend(await asyncio.wait_for(anext(frames), 1))
        finally:
            await frames.aclose()
            source.close()
    actual = np.frombuffer(raw, '<i2').astype(float)
    early = [offset_ms(reference, actual, i) for i in (4800, 9600)]
    late = [offset_ms(reference, actual, i) for i in (31200, 38400)]
    return round(float(np.median(early) - np.median(late)), 1)


async def run(args):
    sys.path.insert(0, str(args.runtime))
    import media

    rows = await media.read_audio_graph()
    nodes = {row['info']['props']['node.name']: str(row['info']['props']['object.serial'])
             for row in rows if row.get('type', '').endswith(':Node')}
    assert set(nodes) == {'Dummy-Driver', 'eyes-test-source', 'eyes-test-sink'}
    target = nodes['eyes-test-sink']
    baseline = await capture(media, target, 0)
    loaded = await capture(media, target, .4)

    original_start = media.start_pipe
    stalled = False

    def start_with_stall(pipe, name):
        out = pipe.get_by_name('out')
        started = time.monotonic()

        def delay(pad, info):
            nonlocal stalled
            if not stalled and time.monotonic() - started >= .85:
                stalled = True
                time.sleep(.045)
            return media.Gst.PadProbeReturn.OK

        if out:
            out.get_static_pad('sink').add_probe(media.Gst.PadProbeType.BUFFER, delay)
        return original_start(pipe, name)

    label = 'buffer_' + args.label
    with patch.object(media, 'start_pipe', start_with_stall):
        await check_headset_continuity.run(SimpleNamespace(
            runtime=args.runtime, label=label, session_start=False, check=False))
    playback = json.loads((check_media.WORK/'results'/f'continuity_{label}.json').read_text())
    assert stalled
    result = dict(private_audio_only=True, quantum=args.quantum, capture_clean_lost_ms=baseline,
                  capture_400ms_stall_lost_ms=loaded, playback_45ms_stall=playback)
    args.report.write_text(json.dumps(result, indent=2), encoding='utf8')
    if args.check:
        assert abs(baseline) < 10 and abs(loaded) < 10, result
        assert playback['max_hole_ms'] == 0 and playback['waveform_correlation'] > .97, result
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--quantum', type=int, choices=(128, 256, 1024), default=256)
    parser.add_argument('--check', action='store_true')
    options = parser.parse_args()
    assert re.fullmatch(r'[a-z0-9_]+', options.label)
    clock = (f'default.clock.rate = 48000 default.clock.quantum = {options.quantum} '
             f'default.clock.min-quantum = {options.quantum} default.clock.max-quantum = {options.quantum}')
    config = check_media.CONF.replace('core.daemon = true', clock + ' core.daemon = true')
    check_media.main(lambda folder: run(options), config, 'buffer_' + options.label + '_driver.log')
