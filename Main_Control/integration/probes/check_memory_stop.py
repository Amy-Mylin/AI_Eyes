"""只核合成内存出口停止回执；不声称任何硬件写零或耳机停声。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import uuid


async def run(ready_file, guidance):
    sys.path.insert(0, str(guidance))
    from nuo_client import NuoClient, mono_ms
    ready = json.loads(ready_file.read_text())
    if ready.get('stop_kind') != 'synthetic_memory_verified':
        raise ValueError('不是显式内存停止夹具')
    rows = []
    async def receive(message):
        rows.append(message)
    prefix = 'qa-memory-' + uuid.uuid4().hex[:8]
    client = NuoClient(ready['host'], ready['port'], instance_id=prefix,
        clock_id=ready['clock_id'], evidence_mode='synthetic',
        guidance_refresh=True, on_receipt=receive, allow_synthetic_memory_stop=True)
    def states(event):
        return [r['data']['state'] for r in rows if r.get('type') == 'playback.status'
                and r.get('data', {}).get('source_event_id') == event]
    async def wait(predicate):
        import time
        until = time.monotonic() + 4
        while not predicate():
            if time.monotonic() > until:
                raise TimeoutError('未收到所需夹具回执')
            await asyncio.sleep(.005)
    async def speak(event, ttl):
        now = mono_ms()
        msg = client._envelope('guidance.event', {'event_id': event,
            'sequence': now,
            'priority': 'navigation', 'issued_mono_ms': now,
            'valid_until_mono_ms': now + ttl, 'state_id': event,
            'text': '前方有障碍，建议从右侧绕。',
            'supersedes_event_id': None, 'interrupt_policy': 'replace_navigation'})
        await client.publish([msg])
    async def cancel(event):
        req = prefix + uuid.uuid4().hex[:5]
        msg = client._envelope('output.cancel', {'scope': 'guidance_event',
            'target_request_id': None, 'target_event_id': event, 'reason': 'qa_cancel',
            'old_generation': None, 'new_generation': None})
        msg.update(request_id=req, deadline_mono_ms=mono_ms() + 1500)
        await client.publish([msg])
        await wait(lambda: any(r.get('type') == 'output.cancel.result'
                              and r.get('request_id') == req for r in rows))
        return next(r['data'] for r in rows if r.get('type') == 'output.cancel.result'
                    and r.get('request_id') == req)
    try:
        await client.connect()
        a, b = prefix + 'A', prefix + 'B'
        await speak(a, 200)
        await wait(lambda: 'cancelled' in states(a))
        await asyncio.sleep(.15)
        first = await cancel(a)
        assert first['device_stopped'] is True and first['basis'] == 'estimated', first
        await speak(b, 500)
        await wait(lambda: 'started' in states(b))
        old = await cancel(a)
        assert old['device_stopped'] is False and 'cancelled' not in states(b), old
        own = await cancel(b)
        assert own['device_stopped'] is True and own['basis'] == 'estimated', own
        return {'evidence_mode': 'synthetic', 'sound_device_opened': False,
            'source': 'TimedMemorySink，非硬件停止证明', 'expired_same_id': first,
            'old_id_did_not_stop_other': old, 'own_current_id': own,
            'states': {a: states(a), b: states(b)}, 'all_passed': True}
    finally:
        await client.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ready', type=Path, required=True)
    p.add_argument('--guidance', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = asyncio.run(run(a.ready, a.guidance))
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))
