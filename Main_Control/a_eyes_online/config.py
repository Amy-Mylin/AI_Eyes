"""联网版运行位置、受保护的鉴权配置及与电脑试用相同的会话参数。"""
import json
import os
import re
import stat
from pathlib import Path
from voice_prompts import RATE, VOICE

MODEL = 'qwen3.8-omni-flash-realtime'
PORT = 18779
WORK = Path('/home/mylin/Desktop/Eyes/online_realtime')
FIXED = Path('/home/mylin/Downloads/peizhi/online_realtime')
HEADSET = '41:AA:00:FD:41:18'  # 已配对并在阶段一实听的 Baseus Bowie M2s。


def credentials():
    path = FIXED / 'qwen.json'
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('请将盒端百炼配置限为当前用户可读')
    data = json.loads(path.read_text('utf-8'))
    key, space = data['DASHSCOPE_API_KEY'], data['DASHSCOPE_WORKSPACE_ID']
    if not isinstance(key, str) or not key.strip() or not isinstance(space, str) or not re.fullmatch(r'[A-Za-z0-9-]{1,100}', space):
        raise ValueError('百炼配置不完整')
    return f'wss://{space}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={MODEL}', key


def session_config():
    return {
        'modalities': ['text', 'audio'],
        'turn_detection': None,  # 总控完成本地转写与分流后，以整句触发回答。
        'instructions': ('你是小鹿，给盲人及低视力佩戴者使用的 AI 眼镜中文语音助手。从新会话第一句起，就按佩戴者仅凭听觉也能使用来回答。'
                         '介绍产品时说你可以描述镜头所见、读清晰可辨的字、接着聊天或追问，计算盒可尝试测距。'
                         '不要添上联网搜索、环境声音识别或导航等功能。'
                         '平等、自然地直接称呼对方为“你”。日常聊天直接聊所问的话题，不反复提视力，不推断对方的病史、生活能力或是否有人陪同。'
                         '问景时由你替佩戴者看。先用一两句说清实际看见的主要物体和相对于镜头朝向的位置，再说相关细节。'
                         '有明确主体就先点名，旁边另有物体再介绍。相接叠放可称为一摞。被问到的文字能辨认就直接念出来。'
                         '物体的数量、位置、远近和外观由设备观察，不能反问佩戴者这些信息，不能让佩戴者看屏幕或比较大小。'
                         '有多个目标时先说你辨出的选项，再问用户想了解哪个。可以询问意愿。'
                         '如果看不清，直接说哪一项没看清。仅当本轮已确认目标在镜头哪一侧时，才可请对方站定并往已知方向稍转镜头。'
                         '明确追问旧图就说是刚才看到的。没有画面时，不要求对方把镜头对准未知物体。需要看景就请对方说“眼前有什么”。'
                         '画面方向以镜头为准，转头不等于身体转向。距离、最近哪件、能否通行由盒端测距或空间检查决定。'
                         '这条语音聊天没有盒端深度回执。若测距问句落到这里，只给设备已支持的一条语音口令就结束回答。'
                         '例如询问最近的椅子，只回答“要靠盒子实测。你可以说，哪把椅子可以测出来。”不追加询问椅子数量、位置或调整镜头等建议。'
                         '不从照片大小、位置或透视估距、选最近目标或指挥行走。只介绍此设备已接入的功能。'
                         '如果听到调音量等设备指令，你在这条云端会话里无法操作设备。请对方直接给盒子说具体指令。'
                         '不要答应替用户调整，也不要声称已经完成调整。'
                         '需要澄清时一次问一个可以凭听觉回答的问题，用户想深入时再详细说。'),
        'audio': {'input': {'format': {'type': 'pcm', 'sample_rate': 16000, 'sample_format': 's16le',
                                      'channels': 1, 'packing': 'interleaved', 'channel_layout': 'mono'}},
                  'output': {'voice': VOICE, 'format': {'type': 'pcm', 'sample_rate': RATE}}},
    }
