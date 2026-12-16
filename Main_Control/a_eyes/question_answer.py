"""复用Nuo的意图路由、图文问答和聊天，原问题传到实际模型。"""
import json
import re
import time
from vision.scene_question import SceneQuestion, is_object_question, is_overview_question


_NO_REPLY = '[NO_REPLY]'
_UNCLEAR = r'我?(?:刚才|刚刚)?我?(?:没有|没能|没)听(?:清楚?|懂)(?:你说的话|你的话|你说的)?'
_RETRY = r'(?:请|麻烦|能不能|能否|可以)?你?(?:再|重新|在)(?:说|讲|重复)(?:一遍|一次|一下)(?:好吗|吗)?'
_RETRY_ONLY = re.compile(rf'(?:抱歉|对不起|不好意思)?(?:{_UNCLEAR}(?:{_RETRY})?|{_RETRY})')


def spoken_chat_reply(text):
    if not text or text.strip().upper().startswith(_NO_REPLY):
        return ''
    def keep_sentence(match):
        sentence = match.group()
        compact = re.sub(r'[\s，,。.!！?？…、：:；;“”"]', '', sentence)
        return '' if _RETRY_ONLY.fullmatch(compact) else sentence
    return re.sub(r'[^。！？!?\n]+[。！？!?]*', keep_sentence, text).strip()


_PASSAGE = re.compile(
    r'(?:能不能|能否|能|可以|可不可以|可否|敢不敢).{0,12}(?:走|过去|通过|通行|前进|绕|迈步)'
    r'|(?:怎么|怎样|如何|哪边|哪个方向|往哪|从哪).{0,8}(?:绕|走|过去|通过|避开)'
    r'|(?:通行|往前走|走过去|绕过去|过得去).{0,5}(?:吗|安全|可以|行不行)'
    r'|(?:走|往|从)(?:左边|右边|左侧|右侧).{0,6}(?:还是|行不行|吗)'
    r'|^(?:可以|能|可不可以|能不能)过[吗么？?。]*$'
    r'|(?:前面|前方|脚下|这边|那里|这里|左边|右边).{0,8}(?:安全|危险|走得通|路通吗)'
    r'|^安全吗[？?。]?$'
)
_DISTANCE = re.compile(
    r'(?:离(?:我|这里|这儿)|距(?:离我|我)|前面|前方|这个|那个|椅子|箱子|障碍|它).{0,12}'
    r'(?:多远|多近|几米|多少米|距离)'
    r'|^(?:(?:有|还有)?(?:多远|多近|几米|多少米)|距离(?:是)?多少)[？?。]?$'
)

_REPHRASE = re.compile(
    r'换(?:个|一个|种|一种).{0,10}(?:说法|表达|措辞|语气)'
    r'|^(?:请|帮我)?(?:再说|重复|复述)(?:一下|一遍|一次)(?:刚才|上一句)?$'
    r'|(?:把|将)(?:你)?(?:刚才|上一句|上一个)(?:的)?(?:回答|描述|说法|说的).{0,12}(?:再说|缩短|改写|复述|简单一点)'
)
_CURRENT_VIEW = re.compile(
    r'(?:前方|前面|眼前|面前|身边|周围)(?:都|现在)?'
    r'(?:(?:有什么|有些什么|有啥|是什么|能看到什么)(?:东西|物体)?(?:$|[，,。！？!?])|有没有|有哪些)'
    r'|(?:画面(?:[里中内上]|左边|右边|中央)|(?:镜头|视野|照片|图片|图)[里中内上])[^。！？!?]{0,28}'
    r'(?:有什么|有啥|是什么|有哪些|有没有|写[了着]?什么|在哪|哪个|多少|几[个件辆人]|颜色|价格|日期)'
    r'|(?:看看|看一下|看下|查看|识别|描述|拍一下)(?:当前|现在|一下)?'
    r'(?:前方|前面|眼前|周围|画面|镜头|视野|这张(?:图|照片)|这块牌子|这个标签)'
    r'|(?:两张图|两张照片|两幅画面).{0,20}(?:区别|不同|哪个)'
    r'|^(?:你)?(?:能|可以)?(?:看到|看见)(?:了)?(?:什么|啥|.{1,14}(?:吗|没))$'
)
_VISIBLE_ATTRIBUTE = re.compile(
    r'^(?:请问|帮我看看|你看看)?(?:这|那|左边|右边|中间|它|墙壁|墙面|地板|地面)'
    r'[\u4e00-\u9fff]{0,14}(?:是什么颜色|什么颜色|什么色|是什么东西|是啥|多少钱|什么价格|生产日期|保质期|写了什么|写着什么|在哪里|在哪儿)$'
    r'|(?:读|念)(?:一下|一遍|出来|给我听)?(?:这|那|上面|画面|牌子|标签).{0,18}(?:字|文字|标价|日期)'
    r'|(?:读|念)(?:一下|一遍)?(?:这块|那块|这个|那个)?(?:牌子|标签)$'
)
_WEATHER_REQUEST = re.compile(
    r'(?:请问|你知道|我想知道|告诉我|(?:帮我|请)?(?:查|看|播报)(?:一?下)?)?'
    r'(?:(?:今天|明天|后天|今晚|现在|目前|当前|外面|当地|实时|这几天|本周|下周)的?){0,2}'
    r'(?:天气(?:预报|情况)?(?:怎么样|怎样|如何|好不好|好吗|吗)?'
    r'|(?:会|是否|在)?下(?:雨|雪)(?:吗|么)|会不会下(?:雨|雪)'
    r'|(?:气温|温度|最高温度|最低温度)(?:是多少|多少度?|几度)?)'
)


def uses_camera(question):
    text = re.sub(r'\s+', '', question).strip('，,。！？!? ').rstrip('呢啊')
    if is_object_question(text) or is_overview_question(text):
        return True
    return not _REPHRASE.search(text) and bool(_CURRENT_VIEW.search(text) or _VISIBLE_ATTRIBUTE.search(text))


def spatial_reply(question):
    if _PASSAGE.search(question):
        return '我还不能判断这里能否通行。'
    if _DISTANCE.search(question):
        return '现在还不能确认距离。'
    return None


def local_reply(question):
    text = re.sub(r'\s+', '', question).strip('，,。！？!? ').rstrip('呢啊')
    if _WEATHER_REQUEST.fullmatch(text):
        return '我现在查不到实时天气。'
    return spatial_reply(question)


def spoken_overview(raw, *, uncertain):
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return '当前看不清是什么。'
    if not isinstance(items, list) or not 1 <= len(items) <= 4:
        return '当前看不清是什么。'
    objects = []
    modifiers = re.compile(r'^(?:一[台个把张件块辆只])?(?:[红橙黄绿蓝紫灰白黑米银棕]色的?)?')
    for item in items:
        phrase = item.strip().rstrip('。，、 ') if isinstance(item, str) else ''
        phrase = re.sub(r'^(?:画面[里中]|画面中央|中央|左侧|右侧|前景)?有', '', phrase, count=1)
        if (not re.fullmatch(r'[\u4e00-\u9fffA-Za-z0-9 ]{1,16}', phrase)
                or re.search(r'不清|无法|不能|未知|不确定|没|可能|疑似|是|应该|请|通行|绕行|[前后左右]走|左转|右转|可走', phrase)):
            return '当前看不清是什么。'
        bare = modifiers.sub('', phrase, count=1)
        if (not bare or bare in ('物体','物品','东西') or
                re.fullmatch(r'(?:深|浅)?[红橙黄绿蓝紫灰白黑米银棕](?:色)?', bare)):
            continue
        if phrase in objects or any(modifiers.sub('', item, count=1) == phrase for item in objects):
            continue
        if bare in objects:
            objects[objects.index(bare)] = phrase
        else:
            objects.append(phrase)
    if not objects:
        return '当前看不清是什么。'
    lead = '画面里好像有' if uncertain else '画面里有'
    return lead+'和'.join(objects[:2])+'。'


class QuestionAnswer(SceneQuestion):
    def __init__(self, client, prefix, *, object_prefix=''):
        super().__init__(client,prefix,object_prefix=object_prefix)
        from chat_adapter import RoleChatSession
        from scene_guard import SceneService
        from aieyes.scene.service import SceneConfig
        self.chat=RoleChatSession(client,system_prompt=(
            '你叫小鹿，是中文语音与视觉辅助伙伴。通常用一两句简短口语回答。'
            '直接回答问题，不使用小可爱等亲昵称呼，不主动邀请唱歌或闲聊。'
            '替用户拟写内容时直接给成稿。写自我介绍时用用户的第一人称，例如“我叫……”。'
            '追问如果要求缩短、重说或换说法，接着最近一次已回答的话题，保留用户已说明的关键事实。'
            f'输入残缺且无法确定意思时只输出{_NO_REPLY}，等待下一句话。'
            '能辨认出完整问题但缺少资料时，简短说出当前缺少什么信息。查询实时数据时，如实说明当前查不到。'
            '依据对话和可核实事实回答，未知时如实说明。现场物体、距离和通行只用本次提供的实际依据。'))
        self.vision=SceneService(vlm=client,config=SceneConfig(vlm_timeout_s=20,vlm_max_tokens=40))

    def ask(self, question='前方有什么？'):
        super().ask(question)
        reply = local_reply(question)
        if reply:
            self.current.update(visual=False, source='voice_only', text=reply, fixed=True)
        else:
            self.current['visual'] = uses_camera(question)

    def update(self, frame, source_ref):
        request=self.current
        if request is None or request.get('visual',True):
            return super().update(frame,source_ref)
        if request['source'] is None:
            if self.future is not None and not self.future.done():return None
            request['source']='voice_only'
            self.future=self.executor.submit(self.infer,None,request['question'],None)
        if 'text' not in request and self.future.done():
            try:request['text']=spoken_chat_reply(self.future.result())
            except Exception as exc:
                request['error']=f'{type(exc).__name__}: {exc}'
                request['text']='这次没能回答，请再问一次。'
        if 'text' in request:
            if not request['text']:
                return dict(silent=True, question_id=request['id'])
            return dict(text=request['text'],key=('scene',request['id'],request['text']),source='voice_only',
                        raw=None if request.get('fixed') else self.last_raw)
        return None

    def infer(self, image, question='前方有什么？', source_ref=None):
        reply = local_reply(question)
        if reply:
            return reply
        if image is None:
            answer = self.client.complete(self.chat.build_prompt(question), images=[], max_tokens=96,
                                          timeout_s=20, temperature=.2)
            self.last_raw = answer
            return answer
        if is_object_question(question):
            return super().infer(image, question, source_ref)
        if is_overview_question(question):
            from aieyes.vision.quality import check_quality
            quality = check_quality(image)
            if not quality.size_ok or quality.is_dark or image.max() == image.min():
                return '当前看不清是什么。'
            prompt = ('图片里最显眼的一个或两个物品叫什么？先说中央可辨认的物品。'
                      '只返回通用物体名称组成的JSON数组，每项一个名称。不要单独写颜色，'
                      '不要列场地和路面栏目。看不清返回["看不清"]。')
            self.last_raw = self.client.complete(self.prefix+prompt, images=[image], max_tokens=40,
                                                 timeout_s=20, temperature=0)
            return spoken_overview(self.last_raw, uncertain=not quality.clear)
        from aieyes.interfaces import ImageFrame
        frame=ImageFrame(image,round(time.monotonic()*1000),frame_id=source_ref or '',source='current_frame_argument')
        result=self.vision.answer(question,frame=frame)
        self.last_raw=result.vlm_text
        return result.text

    def remember_completed(self, answer=None):
        request=self.current
        if request and request.get('text'):
            self.chat.record(request['question'],answer['text'] if answer else request['text'])
