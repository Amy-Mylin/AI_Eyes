"""核对部署、音频和设备枚举，保持取流、收音与声卡流关闭。"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parent
    config_path=Path('/home/mylin/Downloads/peizhi/experience_stage1/output.json')
    config=json.loads(config_path.read_text())
    executable=root/'output/serve_live_output.py'
    frozen=root/'output/serve_output.py'
    if (not executable.is_file() or
            hashlib.sha256(executable.read_bytes()).digest()!=hashlib.sha256(frozen.read_bytes()).digest()):
        raise ValueError('播放器执行文件与关停守护要求的入口未对齐')
    sys.path.insert(0,config['receiver_src'])
    spec=importlib.util.spec_from_file_location('stage1_output_readonly',root/'output/serve_output.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    hashes={name:hashlib.sha256((Path(config['receiver_src'])/name).read_bytes()).hexdigest()
            for name in module.EXPECTED_RECEIVER}
    if hashes!=module.EXPECTED_RECEIVER:raise ValueError('播放器内核版本不符')
    cache=module.cached_phrases(config['assets_dir'],expected_voice=config['expected_voice'],
                               expected_manifest=config['expected_manifest'])
    sys.path.insert(0,'/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581')
    import pyrealsense2 as rs
    serials=[d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    try:
        sink=module.resolve_sink(config['bluetooth_mac'],module.pipewire_dump(),config['sink_profile'])
        headset=dict(available=True,sink=sink)
    except Exception as exc:headset=dict(available=False,reason=str(exc))
    result=dict(schema='eyes-stage1-readiness.v1',software='prepared',cached_phrases=len(cache[0]),
        output_receiver_hashes=hashes,camera_enumerated='045322072127' in serials,
        headset=headset,camera_stream_opened=False,microphone_opened=False,audio_stream_opened=False,
        note='耳机缺席时，验收前连接已知倍思耳机；开始按钮将复核实际输出路由')
    (root/'results/readiness.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
