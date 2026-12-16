"""仅开一次真实AudioSink零回调，保存PipeWire链路快照后立刻关闭。"""

import json
import os
from pathlib import Path
import sys
import time

import serve_live_output as service


def main():
    cfg = service.load_config(service.DEFAULT_CONFIG)
    sys.path.insert(0, cfg['receiver_src'])
    checked = service.preflight(cfg)
    os.environ['XDG_RUNTIME_DIR'] = f'/run/user/{os.getuid()}'
    os.environ['PIPEWIRE_NODE'] = checked['sink']['node_name']
    os.environ['PIPEWIRE_ALSA'] = '{ node.dont-fallback=true node.dont-reconnect=true }'
    from aieyes.audio.output import AudioSink
    sink = AudioSink(device=checked['portaudio_pipewire_device_index'])
    try:
        sink.start()
        time.sleep(.5)
        dump = service.pipewire_dump()
        objects = []
        for item in dump:
            typ = str(item.get('type', '')).split(':')[-1]
            props = (item.get('info') or {}).get('props') or {}
            if (typ in ('Client', 'Link') or
                    typ == 'Node' and (props.get('media.class') in
                    ('Stream/Output/Audio', 'Audio/Sink') or 'pipewire' in str(props.get('node.name', '')))):
                objects.append({'id': item.get('id'), 'type': typ,
                                'state': (item.get('info') or {}).get('state'),
                                'props': {k: v for k, v in props.items() if k in (
                                    'application.process.id', 'application.name', 'client.id',
                                    'media.class', 'node.name', 'node.description',
                                    'api.bluez5.address', 'link.input.node', 'link.output.node',
                                    'target.object', 'object.serial')}})
        result = {'processId': os.getpid(), 'target': checked['sink'],
                  'streamActive': bool(getattr(sink._stream, 'active', False)),
                  'sinkPlaying': sink.is_playing, 'objects': objects,
                  'audioSamplesSubmitted': 0, 'microphoneStarted': False}
        out = Path(cfg['results_dir']) / 'zero_route_probe.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'processId': result['processId'], 'target': result['target'],
                          'streamActive': result['streamActive'], 'objects': len(objects)},
                         ensure_ascii=False))
    finally:
        sink.stop()


if __name__ == '__main__':
    main()
