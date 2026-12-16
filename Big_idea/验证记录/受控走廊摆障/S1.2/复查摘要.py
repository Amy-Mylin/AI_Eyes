"""复查 S1.2 固定交付，旧数据只读，输出到标准输出。"""
from pathlib import Path
import sys
import hashlib
import json

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'S1.1_C①复核'))
import 独立核算


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(base, table):
    for name,h in table.items():
        if digest(base/name)!=h:
            raise ValueError(name+' 发生变化')
    return len(table)


def audit():
    final = HERE/'终验'
    result = dict(original=verify(HERE.parent,read(HERE/'旧证据指纹.json')))
    baseline = read(HERE.parent/'S1.1/统一复验/summary.json')
    for name in ('trend','decision','space','silent'):
        f = HERE/(name+'.py.S11.txt')
        assert baseline['source'][str(Path('A_Eyes_Online/Main_Control/corridor')/(name+'.py'))]==digest(f)
    for sub,a,b in [('专项回归','inputs','outputs'),('原回归','source','output'),('原入口终验','code','evidence')]:
        folder = final/sub
        manifest = read(folder/'summary.json')
        result[sub] = dict(sources=verify(ROOT,manifest[a]),outputs=verify(folder,manifest[b]),
                           summary_sha256=digest(folder/'summary.json'),checks=manifest['checks'])
        assert not manifest.get('failed')
        if isinstance(manifest['checks'],dict):
            assert not manifest['checks']['failed']
    for f in ('depth.jsonl','motion.jsonl'):
        assert digest(final/'原入口终验'/f)==digest(HERE.parent/'S1'/f)
    offsets = read(final/'横移误差复验.json')
    assert len(offsets['normal'])==len(offsets['biased'])==7
    for a,b in zip(offsets['normal'],offsets['biased']):
        assert a['input_pose']==b['input_pose']
    assert offsets['normal'][-1]['stop']['status']=='已观测' and offsets['biased'][-1]['stop']['status']=='受阻'
    result['offset'] = {k:[i['status'] for i in v] for k,v in offsets.items()}
    result['forks'] = {}
    for mode in ('fork','strict'):
        for hz in ('15','30'):
            name = mode+'_'+hz
            rows = read(final/'专项回归'/(name+'.json'))
            before = (read(HERE/'原版关闭收紧.json')[hz]['rows'] if mode=='strict' else
                      read(HERE.parent/'S1.1_C①复核/原轨迹转向.json')[hz])
            assert len(before)==len(rows)
            assert all(all(a[k]==b[k] for k in ('seq','x','z','vx','vz')) for a,b in zip(before,rows))
            def score(items):
                hazard = [r for r in items if r['outer_budget']>=1.50]
                normal = [r for r in items if r['vx']==.375]
                return dict(hazard=len(hazard),false_go=sum(r['status']=='可通行' for r in hazard),
                            normal=len(normal),normal_go=sum(r['status']=='可通行' for r in normal))
            result['forks'][name] = dict(before=score(before),after=score(rows))
    result['controls'] = {}
    for name in ('版本对照','投递','相邻对照'):
        assert digest(HERE/('原版_'+name+'.json'))==digest(HERE.parent/'S1.1_C①复核'/(name+'.json'))
    for f in sorted((final/'专项回归').glob('cross_*.json')):
        rows = read(f)
        danger = [r for r in rows if r['wall_edge']>=1.50]
        normal = [r for r in rows if r['branch']=='straight']
        assert all(r['status']!='可通行' for r in danger)
        assert all(r['status']=='可通行' for r in normal)
        result['controls'][f.stem] = dict(over_wall=len(danger),straight=len(normal),
            right_first=[dict(seq=r['seq'],time=r['now'],enabled=r['ideal'],
                   used=r['trend']['plane_check'],range=r['trend']['checked_range'],
                   events=[e['type'] for e in r['output']['events']])
                   for r in rows if r['branch']=='turn' and r['sign']==1 and not r['step']])
    result['cold'] = 独立核算.cold()
    for k,v in result['cold'].items():
        assert v['status']=='未知' and v['fan_extra']['missing']['地面']['n']>0
    return result


if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False,indent=2))
