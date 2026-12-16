"""复用已测完整VAD及Paraformer末块处理，增加阶段一本地“是什么”口令。"""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--live-ready',type=Path,required=True)
    parser.add_argument('--no-start',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    config_path=Path('/home/mylin/Downloads/peizhi/experience_stage1/microphone.json')
    config=json.loads(config_path.read_text())
    sys.path.insert(0,config['receiver_src'])
    spec=importlib.util.spec_from_file_location('stage1_existing_mic',root/'modules/serve_control_mic.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    config=module.load_config(config_path)
    checked=module.preflight(config)
    if args.no_start:
        print(json.dumps(checked));return
    module.COMMANDS.update({'是什么':'query_obstacle','这是什么':'query_obstacle'})
    module.COMMANDS.update(dict.fromkeys(('前方是什么','前面是什么','前方有什么',
        '前面有什么','眼前有什么','周围有什么','我眼前有什么','看看前面'),'query_scene'))
    original_build=module.build_intent
    def build(text,**kwargs):
        message=original_build(text,**kwargs)
        if message and message['data']['action'] in ('query_obstacle','query_scene'):
            message['type']='stage1.local_query'
        return message
    module.build_intent=build
    def ready(path):
        from aieyes.clock import CLOCK_ID
        value=json.loads(Path(path).read_text())
        sock=Path(value['socket']).resolve()
        if (value.get('schema')!='eyes-live-control.v1' or value.get('mode')!='live'
                or value.get('clock_id')!=CLOCK_ID or not value.get('session_id')
                or not sock.is_relative_to(root/'results') or not sock.is_socket()):
            raise ValueError('阶段一控制入口失效')
        return value
    module.load_ready=ready
    current=ready(args.live_ready)
    config['results_dir']=str(args.live_ready.parent/'microphone')
    asyncio.run(module.serve(config,current,checked,args.live_ready,180))


if __name__=='__main__':main()
