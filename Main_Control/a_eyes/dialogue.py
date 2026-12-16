"""小鹿对话门控。保留完整话语，同音词只在句首结合关键词命中使用。"""
import re
import time


WELCOME = '你好，欢迎使用智能眼镜。'
ACK = '我在。'
WAKE_PREFIX = re.compile(r'小[鹿路度](?:[，,、]?小[鹿路度]){1,3}|小[鹿路]')
SHORT_WAKE = re.compile(rf'(?:{WAKE_PREFIX.pattern})小?')
DOUBLE_ALIAS = re.compile(r'小度[，,、]?小度')
EXACT_DOUBLE_WAKE = frozenset(('小鹿小鹿', '小鹿小'))


def clean_transcript(text):
    return re.sub(r'\s+', '', text or '').strip('，,。！？!? ')


def wake_fragment(text):
    """仅修正很短的呼叫残片；仍须独立关键词命中，不能据此执行控制命令。"""
    candidates = ('小鹿','小路','小鹿小鹿','小路小路','小鹿小','小路小')
    if text == '小':return True
    # 单个替字、漏字或多字；含实际提问/否定时不作呼叫兜底。
    if not 1 < len(text) <= 5 or any(c in text for c in '吗么谁哪为何不别要'):
        return False
    for candidate in candidates:
        if len(text) == len(candidate):
            if sum(a != b for a,b in zip(text,candidate)) <= 1:return True
        elif abs(len(text)-len(candidate)) == 1:
            longer,shorter = (text,candidate) if len(text)>len(candidate) else (candidate,text)
            if any(longer[:i]+longer[i+1:] == shorter for i in range(len(longer))):return True
    return False


def unclear_fragment(text):
    # 本轮实测的残片不交给聊天模型编义；没有声学证据时也不冒充唤醒成功。
    return (len(text) < 2 or wake_fragment(text) or
            text in ('加度小度','小度小度','下路下','下路','那个小'))


class Dialogue:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.reset('preparing')

    def reset(self, phase='waiting'):
        self.phase = phase
        self.listen_from = None
        self.until = 0
        self.wake_from = None
        self.listening_after_wake = False
        self.pending_question = None

    def listen(self, *, after_wake=False):
        now = self.clock()
        self.phase = 'listening'
        self.listening_after_wake = after_wake and self.wake_from is not None
        self.listen_from = self.wake_from if self.listening_after_wake else now
        self.until = now + 10
        self.wake_from = None

    def completed(self, kind):
        if kind == 'welcome':
            self.reset()
        elif kind in ('ack', 'answer', 'confirm'):
            self.listen(after_wake=kind == 'ack')

    def status(self):
        if self.phase == 'listening' and self.clock() >= self.until:
            self.phase = 'waiting'
        return self.phase

    def question(self, text):
        self.reset('answering')
        # 只确认短小且结构明确的问景残句，否定、方向及其他名词不会被补成新指令。
        if (text not in ('前方有什么','前方是什么','前方什么') and
                re.fullmatch(r'前{1,2}方(?:有什(?:么)?|是什(?:么)?|什么?)', text)):
            self.pending_question = '前方有什么'
            self.phase = 'acknowledging'
            return dict(action='confirm_scene',question=self.pending_question,
                        prompt='你是想问前方有什么吗？')
        return dict(action='ask',question=text)

    def wake(self, speech_end):
        self.reset('acknowledging')
        self.wake_from = self.clock() if speech_end is None else speech_end
        return dict(action='wake_ack')

    def accept(self, text, *, keyword_hit=False, own_speech=False, speech_start=None, speech_end=None):
        text = clean_transcript(text)
        control = {'结束':'end', '结束测试':'end', '结束项目':'end', '结束引导':'end',
                   '停止引导':'end', '暂停':'pause', '暂停引导':'pause',
                   '继续':'resume', '继续引导':'resume', '恢复引导':'resume'}
        if text in control:
            self.reset()
            return dict(action=control[text])
        phase = self.status()
        if own_speech or phase == 'preparing' or not text:
            return None
        if text in EXACT_DOUBLE_WAKE or (keyword_hit and SHORT_WAKE.fullmatch(text)):
            return self.wake(speech_end)
        if phase == 'waiting' and DOUBLE_ALIAS.fullmatch(text):
            return self.wake(speech_end)
        prefix = WAKE_PREFIX.match(text)
        if keyword_hit and prefix:
            question = text[prefix.end():].strip('，,、。！!？?')
            if question:return self.question(question)
            return self.wake(speech_end)
        if keyword_hit and wake_fragment(text):
            return self.wake(speech_end)
        if speech_start is None:
            followup = self.status() == 'listening'
        else:
            followup = self.listen_from is not None and self.listen_from <= speech_start < self.until
            if self.wake_from is not None:
                followup = self.wake_from <= speech_start < self.wake_from + 10
        if followup:
            if DOUBLE_ALIAS.fullmatch(text) or (self.listening_after_wake and text == '小路'):
                return self.wake(speech_end)
            if self.pending_question:
                if text in ('是','是的','对','对的','没错','嗯','好','好的','就是','是这个'):
                    question = self.pending_question
                    self.reset('answering')
                    return dict(action='ask',question=question)
                if text in ('不是','不对','不是这个','不用了','取消'):
                    self.pending_question = None
                    self.listen()
                    return dict(action='listen')
            if unclear_fragment(text):
                self.pending_question = None
                return None
            return self.question(text)
        return None
