"""以当前盒端耳机的节点序号锁定音量目标，读回成功后才确认。"""
import asyncio
from dataclasses import dataclass
import re

from media import MediaError, command, read_audio_graph


@dataclass(frozen=True)
class VolumeReceipt:
    status: str
    before: int | None
    after: int | None
    requested: int | None
    prompt: str


async def sink_id(serial):
    graph = await read_audio_graph(timeout=2)
    for node in graph:
        props = (node.get('info') or {}).get('props') or {}
        if node.get('type','').endswith(':Node') and props.get('media.class') == 'Audio/Sink' and (
                str(props.get('object.serial')) == serial):
            return str(node['id'])
    return None


async def read_level(node):
    raw = await command('wpctl', 'get-volume', node, timeout=2)
    found = re.search(rb'Volume:\s*(\d+(?:\.\d+)?)', raw)
    return round(float(found.group(1))*100) if found else None


class VolumeTool:
    def __init__(self, target):
        self.target = target

    async def execute(self, step):
        if step not in (-8, 8):
            raise ValueError('音量工具只接受一次高低调整')
        before = after = requested = None
        try:
            node = await sink_id(self.target)
            if node is not None:
                before = await read_level(node)
            if before is not None:
                if step > 0 and before >= 100:
                    return VolumeReceipt('at_max',before,before,before,'volume_max')
                requested = min(100,before+8) if step > 0 else max(0,before-8)
                if requested == before:
                    return VolumeReceipt('at_min',before,before,before,'volume_min')
                # 只写一次绝对值。读取失败时不重试相对步进。
                if await sink_id(self.target) == node:
                    await command('wpctl','set-volume',node,f'{requested/100:.2f}',timeout=2)
                    if await sink_id(self.target) == node:
                        after = await read_level(node)
                        if after == requested:
                            return VolumeReceipt('completed',before,after,requested,
                                                 'volume_up' if step > 0 else 'volume_down')
        except (MediaError,TimeoutError,OSError,ValueError):
            pass
        return VolumeReceipt('unconfirmed',before,after,requested,'volume_failed')
