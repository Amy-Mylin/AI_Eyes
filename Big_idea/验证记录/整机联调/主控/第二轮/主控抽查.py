"""主控本机抽查。根目录运行，不导入真实播放器，不启动设备，结果送标准输出。"""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

root = Path.cwd()
modules = root / 'A_Eyes_Online/Main_Control'
sys.path[:0] = [str(modules), str(modules / 'wearable_session')]
from wearable_session import joint
from verify_stationary_stop import FakeConversation, StationaryStopAdapter, verify
from corridor.route_evidence import build_receipts, demo_observation
from short_route.checked import check_receipts


def route_test(case):
    task = joint.ShortRoute(joint.synthetic_route(), task_id='review', destination='合成端点')
    loc = joint.synthetic_location(task, 0, z=.02)
    obs = demo_observation(loc)
    if case == '原始停步否决':
        obs['spatial']['stop_space_valid'] = False
    row = build_receipts(loc, observation=obs)
    if case == '回执停步否决':
        row['spatial']['stop_space_valid'] = False
    if case == '缺少停步结论':
        row['spatial'].pop('stop_space_valid')
    if case == '朝向相反':
        row['body_evidence']['vector_route'] = [0., 0., -1.]
    if case == '错帧':
        row['spatial']['frame_id'] = 'previous'
    now = loc['rgb_timestamp_ms']
    saved = deepcopy(row)
    checked = check_receipts(loc, None, row, now_ms=now, synthetic=True)
    verdict = task.consume_location(loc, now_ms=now,
        **{k:checked[k] for k in ('body_forward_route', 'body_evidence', 'spatial')})
    t = verdict['task']
    assert not t['live_actionable'] and saved == row
    return dict(input=case, expected_candidate=case == '正常', candidate=t['actionable'],
                body=checked['diagnostics']['body'], space=checked['diagnostics']['spatial'],
                reason=t['reason'], live=t['live_actionable'])


async def sound_test(case):
    clock = [1000]
    inside, release = asyncio.Event(), asyncio.Event()
    conv = FakeConversation()
    interrupt = conv.interrupt
    async def pending(*args, **kwargs):
        await interrupt(*args, **kwargs)
        inside.set()
        await release.wait()
    conv.interrupt = pending
    adapter = StationaryStopAdapter(conv, fixture=True, clock_ms=lambda:clock[0])
    message = asyncio.create_task(adapter.inject_fixture('sample', 1400))
    await asyncio.wait_for(inside.wait(), timeout=2)
    cancelled = None
    if case == '截止时刻':
        clock[0] = 1400
    if case == '过期':
        clock[0] = 1401
    if case == '撤销':
        cancelled = adapter.cancel_verified('sample')
    if case == '会话结束':
        await adapter.stop()
    release.set()
    result = await message
    actions = deepcopy(conv.player.actions)
    await adapter.stop()
    return dict(input=case, expected_push=case == '正常', now=clock[0], deadline=1400,
                cancelled=cancelled, result=result, pushed=any(x[0]=='push' for x in actions), actions=actions)


async def main():
    files = ['wearable_session/joint.py','wearable_session/run.py','wearable_session/stationary_stop_adapter.py',
             'wearable_session/verify_stationary_stop.py','short_route/checked.py','corridor/route_evidence.py']
    def versions():
        return {n:hashlib.sha256((modules/n).read_bytes()).hexdigest() for n in files}
    before = versions()
    ref = root/'A_Eyes_Online/联网链路测试/整机联调/第二轮'
    frozen = json.loads((ref/'联跑当前版_v2.json').read_bytes())
    speaker = json.loads((ref/'原地实听准备/静音适配验证.json').read_bytes())
    baseline = joint.run_joint()
    silent = await verify()
    print(json.dumps(dict(files=before, joint_matches=baseline == frozen,
        sound_matches=json.loads(json.dumps(silent)) == speaker,
        actual_route_permit=baseline['movement_permission'], first_blocker=baseline['first_real_blocker'],
        synthetic_route=[route_test(c) for c in ('正常','错帧','原始停步否决','回执停步否决','缺少停步结论','朝向相反')],
        fake_output=[await sound_test(c) for c in ('正常','截止时刻','过期','撤销','会话结束')],
        version_unchanged=versions() == before), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
