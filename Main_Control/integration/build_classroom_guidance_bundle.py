"""冻结本轮教室主控、空间、唯一输出源码，保留每件原文件指纹。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]


def build(destination):
    base = ROOT/'Main_Control/spatial_check/contract_candidate/results/wearable_entry_6151c77e79ac_sha256.txt'
    paths = {line.split('  ',1)[1] for line in base.read_text().splitlines() if line.strip()}
    for folder in ('Main_Control/spatial_check','Main_Control/spatial_check/contract_candidate'):
        for path in (ROOT/folder).glob('*'):
            if path.suffix in ('.py','.c') and not path.name.startswith('test_'):
                paths.add(path.relative_to(ROOT).as_posix())
    paths.update(('Main_Control/guidance_control/policy.py','Main_Control/route_navigation/navigation.py'))
    # 合成回放试验档必须可随包加载；正式 live 档案由 peizhi 同目录加载。
    paths.add('Main_Control/spatial_check/fixed_person_trial.json')
    paths.add('Main_Control/spatial_check/controlled_single_chair_trial.json')
    paths.add('Main_Control/spatial_check/contract_candidate/classroom-guidance-candidate.json')
    sources = {f'app/{relative}': ROOT/relative for relative in paths}
    receiver = ROOT/'Main_Control/guidance_control/nuo_receiver_candidate/classroom_v1'
    for path in (receiver/'src').rglob('*.py'):
        sources['receiver/src/'+path.relative_to(receiver/'src').as_posix()] = path
    for name in ('serve_output.py','output_guard.py','headset_profile.py'):
        sources['output/'+name] = receiver/name
    records = []
    for relative,path in sorted(sources.items()):
        records.append({'path':relative,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    digest = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    target = destination/('classroom_guidance_'+digest[:12])
    if target.exists():
        raise FileExistsError('已冻结目录已存在')
    for relative,path in sources.items():
        output = target/relative
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,output)
    manifest = {'schema':'classroom-guidance-source-bundle.v1','source_sha256':digest,
        'files':records,'entry':'app/Main_Control/spatial_check/contract_candidate/run_live_contract.py',
        'native_compilation':'在盒端以相同源码另记二进制SHA',
        'site_verification':'佩戴地面、中心界和受控场地仍待实测'}
    (target/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    return target,manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    directory,manifest=build(args.out)
    print(json.dumps({'path':str(directory),'source_sha256':manifest['source_sha256'],
                      'count':len(manifest['files'])},ensure_ascii=False))
