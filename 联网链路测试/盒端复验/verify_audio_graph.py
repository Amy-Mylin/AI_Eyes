"""复验声卡完整快照、连续删除、未知增量，以及音量写入前的目标复核。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys


async def verify(runtime, original):
    sys.path.insert(0, str(runtime))
    import server
    import media
    import volume
    from config import HEADSET

    raw = original.read_bytes()
    try:
        json.loads(raw)
    except json.JSONDecodeError as err:
        old_error = err.msg
    else:
        raise AssertionError('需要原来能复现错误的多段虚拟设备数据')
    assert old_error == 'Extra data'
    restored = media.decode_audio_graph(raw)
    assert any(r.get('type') == 'PipeWire:Interface:Core' for r in restored)

    def node(ident, cls, serial, address):
        return dict(id=ident,type='PipeWire:Interface:Node',info={'props':{
            'media.class':cls,'api.bluez5.address':address,'api.bluez5.profile':'headset-head-unit','object.serial':serial}})
    base = [{'id':0,'type':'PipeWire:Interface:Core','info':{}},
            {'id':3,'type':'PipeWire:Interface:Client','info':{}},
            node(5,'Audio/Source',50,HEADSET),node(6,'Audio/Sink',60,HEADSET),
            node(7,'Audio/Sink',70,'00:00:00:00:00:00')]
    pair = {'Audio/Source':'50','Audio/Sink':'60'}
    def wire(*batches):
        return ('\n'.join(json.dumps(v) for v in batches)+'\n').encode()
    removed = [{'id':6,'info':None}]
    unrelated = [{'id':7,'info':None}]
    changed = [{'id':6,'info':{'state':'idle'}}]
    assert media.headset_nodes(media.decode_audio_graph(wire(removed,base))) == pair
    graph = media.decode_audio_graph(wire(base,unrelated,unrelated))
    assert media.headset_nodes(graph)==pair and not any(r['id']==7 for r in graph)
    assert media.headset_nodes(media.decode_audio_graph(wire(base,removed))) == {'Audio/Source':'50'}
    assert media.headset_nodes(media.decode_audio_graph(wire(base,changed,base))) == pair
    for bad in (wire(changed),wire(base,changed),wire(base,[{'id':0,'info':None}]),wire(base)+b'{'):
        try:media.decode_audio_graph(bad)
        except ValueError:pass
        else:raise AssertionError('不完整的最新图不能使用旧端点')

    queue = []
    calls = []
    async def command(*args, **kwargs):
        calls.append(args)
        if args[0]=='pw-dump':
            return queue.pop(0)
        if args[:2]==('wpctl','get-volume'):
            return b'Volume: 0.72'
        raise AssertionError('不应向消失或身份不明的节点写入音量')
    media.command=volume.command=command
    media.legacy_available=lambda: None
    queue.extend([wire(base,changed),wire(base,unrelated)])
    assert (await media.audio_nodes())[0]==pair and not queue
    m=media.Media()
    m.routes=pair
    queue.append(wire(base,removed))
    try:await m.guard()
    except media.MediaError as err:assert '连接已变化' in str(err)
    else:raise AssertionError('真实移除需要结束会话')
    queue.extend([wire(base,changed)]*3)
    try:await media.audio_nodes()
    except media.MediaError as err:assert '不完整' in str(err)
    else:raise AssertionError('持续缺少完整快照必须报错')
    queue.extend([wire(base),wire(base,removed)])
    result=await volume.VolumeTool('60').execute(-8)
    assert result.status=='unconfirmed' and not queue and not any(c[:2]==('wpctl','set-volume') for c in calls)
    return dict(pass_all=True,original_error=old_error,source='captured private PipeWire graph',
                recovered_objects=len(restored), removal_observed=True, unknown_retried=True,
                stale_volume_writes=0, physical_devices=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('runtime','original','report'):
        ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args()
    out=asyncio.run(verify(args.runtime,args.original))
    args.report.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n','utf8')
    print(json.dumps(out,ensure_ascii=False))
