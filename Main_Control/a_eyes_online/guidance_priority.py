"""只接收本机正式主控的抢占通知，危险语音仍归正式引导输出。"""
import asyncio
import json
import os
from pathlib import Path
import re
import socket
import struct
import time


def live_controller(pid):
    try:
        args = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    except (OSError, ValueError):
        return False
    script = (r'/home/mylin/Desktop/Eyes/control_stack/releases/classroom_guidance_[0-9a-f]{12}'
              r'/app/Main_Control/spatial_check/contract_candidate/run_live_contract\.py')
    return '--start' in args and '--guidance-policy' in args and any(re.fullmatch(script, a) for a in args)


async def receive(sock, on_emergency, trusted_sender):
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    loop.add_reader(sock.fileno(), ready.set)
    last = {}
    try:
        while True:
            await ready.wait()
            ready.clear()
            while True:
                try:
                    raw, ancillary, flags, _ = sock.recvmsg(16384, socket.CMSG_SPACE(12))
                except BlockingIOError:
                    break
                cred = next((val for level, typ, val in ancillary
                             if level == socket.SOL_SOCKET and typ == socket.SCM_CREDENTIALS), None)
                if flags or not cred or len(cred) < 12:
                    continue
                pid, uid, _ = struct.unpack('3i', cred[:12])
                if uid != os.getuid() or not trusted_sender(pid):
                    continue
                try:
                    event = json.loads(raw)
                    data, producer = event['data'], event['producer']
                    instance = producer['instance_id']
                    now = time.monotonic_ns() // 1_000_000
                    issued, stamp, until = data['issued_mono_ms'], event['timestamp_mono_ms'], data['valid_until_mono_ms']
                    seq, event_id = data['sequence'], data['event_id']
                    if (event['type'] != 'guidance.event' or event['schema_version'] != 'interaction.v0.1'
                            or event['clock_id'] != 'aieyes-monotonic-boot' or event['evidence_mode'] != 'live'
                            or producer['role'] != 'main_control' or not re.fullmatch(r'live-main-[0-9a-f]{10}', instance)
                            or data['priority'] != 'emergency' or data['interrupt_policy'] != 'preempt_ordinary'
                            or not all(type(n) is int for n in (issued, stamp, until, seq))
                            or not (0 <= issued <= stamp <= now < until <= stamp + 500)
                            or not isinstance(event_id, str) or not event_id.startswith('event-' + instance + '-')):
                        continue
                except (ValueError, KeyError, TypeError):
                    continue
                last = {k:v for k,v in last.items() if v[1] > now}
                key = (pid, instance, event_id)
                if key in last and (last[key][0] >= seq or last[key][1] >= until):
                    continue
                last[key] = seq, until
                await on_emergency(event_id, until)
    finally:
        loop.remove_reader(sock.fileno())


async def listen_emergencies(on_emergency):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        sock.setblocking(False)
        sock.bind(f'\0a-eyes-online-priority-{os.getuid()}')
        await receive(sock, on_emergency, live_controller)
