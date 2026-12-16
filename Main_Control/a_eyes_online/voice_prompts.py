"""本地可验证反馈使用千问原音。每个固定结果对应一句完整语音。"""
import hashlib
import json
from pathlib import Path
import math

PROMPTS = {
    'target_carton':'看到了纸箱。',
    'target_chair':'看到了椅子。',
    'target_uncertain_data':'这次没能确认物体和深度的位置对应。',
    'target_center':'刚才它在镜头正前方。如果朝这个方向直走，会遇到它。',
    'target_side':'刚才它在镜头侧边，还不能确定身体经过时会不会碰到。',
    'target_uncertain':'深度信息不够，还不能确认它是否挡路。',
    'target_heading':'刚才只确定了镜头方向，身体要走的方向还没确认。',
    'target_changed':'画面变了，刚才的位置需要重新确认。',
    'target_which':'请说想找的物体，也可以问我，眼前有什么。',
    'target_chair_where':'我还没确定是哪把。你可以说，离我最近的那把椅子。',
    'target_left_right':'镜头左边和右边都有物体。你想先了解哪边？',
    'target_left_middle':'镜头左边和中间都有物体。你想先了解哪个？',
    'target_middle_right':'镜头中间和右边都有物体。你想先了解哪个？',
    'target_stack_choice':'想问叠在一起的物体，可以说整摞，也可以说物体名称。',
    'target_carton_chair':'你指的是纸箱、椅子，还是别的物体？',
    'target_missing':'这次画面里没有认出你说的物体。',
    'volume_down': '音量调低了。',
    'volume_up': '音量调高了。',
    'volume_min': '音量已经是最低了。',
    'volume_max': '音量已经是最高了。',
    'volume_failed': '这次没能确认音量变化。',
    'keep_volume': '好，音量保持不变。',
    'clarify_volume': '你想把音量调高一点，还是调低一点？',
    'clarify_action': '请说清楚，你想让我调什么？',
    'clarify_safety': '你想问前面有没有遮挡，还是想问能不能通行？',
    'frame_unavailable': '我没有取得当前画面，请稍后再看一次。',
    'history_unavailable': '我没有可用的上一张画面。',
    'vision_unavailable': '我现在看不到画面，请开启看景后再问一次。',
    'cloud_unavailable': '我暂时连不上千问，你可以稍后再问。',
    'obstruction_blocked': '镜头正前方近处有遮挡。',
    'obstruction_clear': '镜头正前方近处暂未发现遮挡。',
    'obstruction_unknown': '目前无法确认。',
    'reason_no_near': '刚才近处没测到遮挡，但有些区域没看全。',
    'reason_unstable': '刚才测到了近点，但无法确认它形成了遮挡。',
    'reason_no_depth': '刚才没有可用的深度数据。',
    'reason_stale': '刚才的深度数据已经失效。',
    'reason_evidence': '刚才的深度证据不足以判断前方有没有遮挡。',
    'passage_unknown': '目前无法确认能否通行。',
    'distance_clarify': '请把距离问题再说一遍，例如它离我多远。',
    'speech_retry': '这句没听清，请再说一遍。',
    'distance_unknown': '深度信息不够，暂时测不出距离。',
    'distance_edge': '镜头只拍到目标的一部分，这次没量准距离。',
    'chairs_edge_right': '镜头右侧的椅子没量准。请站定，把镜头向右转一点。',
    'chairs_edge_left': '镜头左侧的椅子没量准。请站定，把镜头向左转一点。',
    'chairs_unmeasured': '这次没量准椅子的距离。可以说，再测一次。',
    'chair_rank_unknown': '目前还不能确认哪把最近。',
    'chair_left': '镜头左侧的椅子。',
    'chair_right': '镜头右侧的椅子。',
    'chair_middle': '镜头视野正中的椅子。',
    'chair_upper': '镜头视野偏上的椅子。',
    'chair_lower': '镜头视野偏下的椅子。',
    'distance_intro': '距镜头约',
    'distance_point': '点',
    'distance_meter': '米。',
}
DIGITS = '零一二三四五六七八九'
PROMPTS.update({f'distance_digit_{i}': digit for i, digit in enumerate(DIGITS)})
RATE = 24000
VOICE = 'longanlingxin'


def distance_reply(distance, clips, prefix=None):
    # 读到分米，避免把显示位数误当成实测精度。
    decimetres = math.floor(distance * 10 + .5)
    metres, tenth = divmod(decimetres, 10)
    keys = ['distance_intro', f'distance_digit_{metres}']
    if tenth:
        keys.extend(('distance_point', f'distance_digit_{tenth}'))
    keys.append('distance_meter')
    if prefix:
        keys.insert(0, prefix)
    return (PROMPTS[prefix] if prefix else '') + f'距镜头约 {decimetres / 10:g} 米。', b''.join(clips[k] for k in keys)


def load_prompts(folder: Path, model: str):
    manifest = json.loads((folder / 'manifest.json').read_text('utf-8'))
    if manifest['model'] != model or manifest['voice'] != VOICE or manifest['sample_rate'] != RATE:
        raise ValueError('本地语音与当前千问的音色配置不一致')
    result = {}
    for name, text in PROMPTS.items():
        item = manifest['clips'][name]
        pcm = (folder / f'{name}.pcm').read_bytes()
        if item['text'] != text or not 0 < len(pcm) <= RATE * 12 or len(pcm) % 2 or (
                hashlib.sha256(pcm).hexdigest() != item['sha256']):
            raise ValueError(f'本地语音文件校验失败：{name}')
        result[name] = pcm
    return result
