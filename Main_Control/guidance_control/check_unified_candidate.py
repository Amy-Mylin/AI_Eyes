"""一条命令复验已存彩深到私有交互引擎的完整软件链。"""
import argparse
import asyncio
import json
import hashlib
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
import uuid


async def check(config):
    required = ('python', 'source_python', 'receiver', 'assets', 'capture', 'release', 'output_root')
    for key in required:
        if not isinstance(config.get(key), str) or not Path(config[key]).exists():
            raise ValueError(f'候选检查路径无效: {key}')
    if config.get('schema') != 'unified-guidance-check.v1':
        raise ValueError('候选检查配置版本不符')
    guidance = Path(__file__).resolve().parent
    app = guidance.parent.parent
    manifest_file = app / 'bundle_manifest.json'
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        for name, meta in manifest['files'].items():
            source = app / name
            if not source.resolve().is_relative_to(app.resolve()):
                raise ValueError('候选清单包含越界路径')
            if hashlib.sha256(source.read_bytes()).hexdigest() != meta['sha256']:
                raise ValueError(f'候选源码已改变: {name}')
        if hashlib.sha256((Path(config['assets'])/'manifest.json').read_bytes()).hexdigest() != manifest['voiceManifestSha256']:
            raise ValueError('提示音清单与候选包不一致')
        for name, expected in manifest.get('receiverFiles', {}).items():
            if hashlib.sha256((Path(config['receiver'])/name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'接收端与候选包不一致: {name}')
    source_cli = guidance.parent / 'spatial_check/contract_candidate/run_saved_rgbd_to_nuo.py'
    if not source_cli.is_file():
        raise FileNotFoundError('候选生产端脚本缺失')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(config['output_root']) / f'check_{stamp}_{uuid.uuid4().hex[:6]}'
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1')
    server = None
    client = None
    server_err = (output / 'server_stderr.log').open('wb')
    try:
        server = await asyncio.create_subprocess_exec(
            config['python'], '-B', str(guidance / 'serve_nuo_silent.py'),
            '--nuo', config['receiver'], '--assets', config['assets'],
            '--out', str(output / 'receiver'), '--seconds', '90',
            stdout=asyncio.subprocess.PIPE, stderr=server_err, env=env)
        line = await asyncio.wait_for(server.stdout.readline(), 15)
        endpoint = json.loads(line)
        if endpoint.get('host') != '127.0.0.1':
            raise ValueError('私有检查只能连接本机回环端口')
        print('私有静音输出就绪，正在读取保存的原始彩深。', flush=True)
        client = await asyncio.create_subprocess_exec(
            config['source_python'], '-B', str(source_cli), '--capture', config['capture'],
            '--range', config.get('range', '3187:3249'),
            '--endpoint', f"127.0.0.1:{endpoint['port']}", '--clock-id', endpoint['clock_id'],
            '--release', config['release'], '--guidance-dir', str(guidance),
            '--output', str(output / 'pipeline.json'),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env)
        stdout, stderr = await asyncio.wait_for(client.communicate(), 60)
        (output / 'client_stdout.log').write_bytes(stdout)
        (output / 'client_stderr.log').write_bytes(stderr)
        if client.returncode:
            raise RuntimeError(f'生产端检查失败，日志位于 {output}')
        tail = await asyncio.wait_for(server.communicate(), 10)
        (output / 'server_stdout.log').write_bytes(line + tail[0])
        if server.returncode:
            raise RuntimeError(f'私有接收端退出异常，日志位于 {output}')
        result = json.loads((output / 'pipeline.json').read_text())
        sink = json.loads((output / 'receiver/output.json').read_text())
        states = result.get('riskPlaybackReceiptStates', result['playbackReceiptStates'])
        risk_text = (result.get('firstRisk') or {}).get('data', {}).get('text')
        starts = [row for row in sink['operations']
                  if row['op'] == 'silent_start' and row['piece'].startswith('guidance')
                  and row['text'] == risk_text]
        checks = {
            'source_files_processed': result['attemptedFrames'] > 0,
            'local_observation_started': result['startResult']['accepted']
                and result['startResult'].get('observation_only') is True,
            'one_risk_event': result['initialRiskEvents'] == 1,
            'one_silent_playback': len(starts) == 1,
            'completed_receipt': states.get('completed', 0) == 1,
            'no_transport_error': not result['deliveryErrors'],
            'ended': result['endResult']['actual_mode'] == 'idle',
            'end_confirmation_completed': any(
                item.get('action') == 'end_guidance' and item.get('verified') is True
                for item in result.get('controlAcknowledgements', [])),
            'no_walk_permission': all(row['stopRequired'] and row['footSpaceConfirmed'] is False
                                      for row in result['rows']),
            'no_live_audio_claim': result['actualAudioPlayed'] is False,
        }
        summary = {'schema': 'unified-guidance-check-result.v1',
                   'scope': 'stored RGB/Z16, private replay clock, synthetic controls and silent PCM output',
                   'checks': checks, 'passed': all(checks.values()), 'output': str(output)}
        (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if summary['passed'] else 1
    finally:
        for process in (client, server):
            if process is not None and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 3)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
        server_err.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(
        '/home/mylin/Downloads/peizhi/control_stack/unified_candidate_check.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    sys.exit(asyncio.run(check(config)))
