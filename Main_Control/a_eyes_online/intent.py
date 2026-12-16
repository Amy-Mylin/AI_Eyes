"""总控按完整转写选择行动。只有匹配到明确命令才产生盒内工具调用。"""
from dataclasses import dataclass
from enum import StrEnum
import re
import time
import unicodedata


class Intent(StrEnum):
    VOLUME_DOWN = 'volume_down'
    VOLUME_UP = 'volume_up'
    CLARIFY_VOLUME = 'clarify_volume'
    CLARIFY_ACTION = 'clarify_action'
    KEEP_VOLUME = 'keep_volume'
    LOCAL_OBSTRUCTION = 'local_obstruction'
    TARGET_PATH = 'target_path'
    EXPLAIN_OBSTRUCTION = 'explain_obstruction'
    LOCAL_PASSAGE = 'local_passage'
    LOCAL_DISTANCE = 'local_distance'
    CLARIFY_DISTANCE = 'distance_clarify'
    CLARIFY_SAFETY = 'clarify_safety'
    STOP_SPEECH = 'stop_speech'
    CLOUD_VISION = 'cloud_vision'
    CLOUD_CHAT = 'cloud_chat'


@dataclass(frozen=True)
class Decision:
    intent: Intent
    tool: str | None = None
    step: int = 0


VOLUME_TARGET = r'(?:耳机(?:的)?(?:音量|声音)|音量|声音|声儿)'
PREFIX = r'(?:请|麻烦|可以|能不能|能否|帮我|给我|把|将|让)*'
STEP_SIZE = r'(?:(?:一)?点(?:儿|点)?|一些|一格)'
AMOUNT = STEP_SIZE + '?'
SUFFIX = r'(?:吧|啊|呀|呗|好吗|好不好|行吗|可以吗)?'
LEVELS = {
    Intent.VOLUME_DOWN: rf'(?:再)?(?:(?:调低|降低|减小|调小|降){AMOUNT}|(?:低|小){STEP_SIZE})',
    Intent.VOLUME_UP: rf'(?:再)?(?:(?:调高|调大|提高|升高|加大|升){AMOUNT}|(?:高|大){STEP_SIZE})',
}
FULL_VOLUME = {
    label: re.compile(PREFIX + VOLUME_TARGET + pattern + SUFFIX + '|' +
                      PREFIX + pattern + VOLUME_TARGET + AMOUNT + SUFFIX)
    for label, pattern in LEVELS.items()
}
SHORT_VOLUME = {label: re.compile(PREFIX + pattern + SUFFIX) for label, pattern in LEVELS.items()}
VOLUME_WORD = re.compile(VOLUME_TARGET)
# 引述、讲解、假设和对设备之外事物的描述都保留给开放对话。
META = re.compile(r'如果|假如|假设|刚才|他说|她说|有人说|这句话|的意思|如何|怎么|教程|例子|解释|为什么|跟我说|复述|读一遍')
NEGATION = re.compile(r'(?:不要|别再|别|不用|不必|无需|保持|不想|不能)')
VISION = re.compile(r'眼前|眼睛前|面前|前方|前面|看看|看一看|这是什么|那是什么|什么颜色|看到了什么|画面|镜头|看见|帮我识别|旁边是什么|什么样子')
PRINTED_ITEM = r'(?:这|那)?(?:个|张|块|份|本)?(?:牌子|标签|门牌|路牌|招牌|纸条|纸|包装|菜单|说明书)(?:上面?|里)?'
READ_PRINT = re.compile(r'(?:请问|请|麻烦)?(?:你|您)?(?:能不能|可以)?(?:帮我|给我)?'
                        rf'(?:(?:读|念)(?:一下|一遍|一读|一念)?{PRINTED_ITEM}(?:写的|印的|的)?(?:字|文字|内容)?|'
                        rf'{PRINTED_ITEM}(?:写|印)(?:着|了|的是)?(?:什么|啥))(?:吧|呢|吗)?')
FRONT = r'(?:我的?|正)?(?:正前方|前方|前面|前头|眼前|面前)'
OBSTRUCTION = re.compile(
    PREFIX + r'(?:现在)?(?:看看|看一下|确认一下)?' + FRONT + r'(?:近处|近一点)?(?:'
    r'(?:被)?(?:挡住|挡着|挡路|受阻|堵住|堵着)(?:了)?(?:吗|没|没有)|'
    r'(?:有没有|是否有|是不是有|有)(?:障碍物?|遮挡|阻挡|东西挡路|东西挡着|东西挡住)(?:吗|没有)?'
    r')' + SUFFIX)
PASSAGE = re.compile(
    r'(?:现在|这边|这里|往前|继续|' + FRONT + r')?'
    r'(?:(?:能不能|可不可以|能否)(?:继续|往前|向前)?(?:走过去|走|过去|通过|通行)(?:了)?(?:吗|么|呢)?|'
    r'(?:能|可以)(?:继续|往前|向前)?(?:走过去|走|过去|通过|通行)(?:了)?(?:吗|么|呢)|'
    r'(?:走得过去|过得去|走不过去|过不去)吗)$')
OTHER_ACTION = re.compile(r'^(?:请|帮我|给我|我说)?(?:停一下|停止|暂停一下|停一停|调一下|调一调|开一下|关一下|取消一下|开大一点|关小一点|快一点|慢一点|往前走|向左走|向右走|绕过去|带我过去|开始导航|继续导航|停止导航)(?:吧|呗|嘛|啊)?$')

PLACE = re.compile(r'前面|前头|前边|前方|眼前|面前|脚前|这条路|这段路|这里|这儿|这边|路口|过道|通道|路上')
BLOCK = re.compile(r'障碍|受阻|遮挡|阻挡|阻碍|挡|拦|堵')
WALK = re.compile(r'(?:能不能|可不可以|能否|可否|能|可以)(?:安全|直接|继续|往前|向前|从这儿|从这里)*(?:走|通行|通过|过去|过)'
                  r'(?:去|了)?[吗嘛么呢啊呀吧]*$|是否(?:能走|可以过)|能过不能过|过得去|走得通|能安全通过')
SAFETY = re.compile(r'安全|能走|能过|能通行|能通过|能往前|能向前|好不好走|该怎么走|该往哪|能不能走|可以走|可以过|走不走得|过不过得|过不去')
MENTION = re.compile(r'复述|翻译|读一遍|跟我说|是什么意思|这句话.{0,4}(?:意思|发音|怎么读)|这个词|教程|举个例子')
REFER = re.compile(r'刚才(?:的|那|看)|上(?:一)?张|之前(?:的|那|看)|前一张')
NEW_VIEW = re.compile(r'现在|当前|此刻|眼下|这会儿|此时|再(?:看|帮我看)|重新(?:看|拍)|最新|新画面|再拍')
REFERENT = re.compile(r'^(?:它|他|她|那(?:个|件|只|把|台|种))')
CURRENT_OBJECT = re.compile(r'它|那个|那个人|那件|那只|那把|那台|这件|这只|这把|这台')
VISIBLE_CHANGE = re.compile(r'在哪|哪里|哪儿|还在|还看得见|什么样|变成|颜色|移开|挪开|走开|拿着|穿着|拿的|穿的')
DISTANCE_STUB = re.compile(r'(?:那(?:么)?)?[它他她看]?(?:距离?|离)(?:我|镜头|相机)有?(?:多|多少)$')
REMEASURE = re.compile(r'(?:那|现在|这次)?(?:请|麻烦)?(?:帮我|给我)?(?:再|重新)(?:量|测)(?:一量|一测|一次|一遍|一下|下)?'
                       r'(?:(?:它|他|她)的)?(?:距离)?(?:吧|呢|啊)?')
REMEASURE_HOMOPHONE = re.compile(r'(?:现在|那)?再亮一(?:次|遍|下)[吧呢]?')
MEASURE_REQUEST = re.compile(r'(?:那|现在)?(?:请|麻烦|先生)?(?:先)?(?:帮我|给我)?(?:量|测)(?:一量|一测|一下|一次)'
                             r'(?:距离)?[吧呢啊]?')
UNCLEAR_MEASURE = re.compile(r'(?:那|现在)?(?:请|麻烦|先生)?(?:先)?(?:帮我|给我)(?:亮|晾|量|测)一(?:下|次)?[吧呢啊]?')
DISTANCE_NOW = re.compile(r'(?:那(?:么)?)?(?:它|他|她)?(?:现在|这次|这会儿)呢')
DEPTH_REQUEST = re.compile(
    r'(?:你|小鹿)?(?:现(?:在)?|先)?(?:请|帮我|给我|能不能|可以)?'
    r'(?:调用|用|读取|查看|查(?:看)?)(?:一下)?(?:相机的|盒端的)?'
    r'深度(?:信息|数据|相机|画面)?'
    r'(?:(?:来)?(?:看一(?:下)?|看看|核对一下|量一下|测一下|测距|量距离|测距离))?'
    r'(?:吧|呢|啊|吗|好吗|行吗)?')
# 谓语转写错漏时，只接受仍带“一下”“深度信息/数据”和查看动作的短句。
PARTIAL_DEPTH_REQUEST = re.compile(
    r'[你您我有给帮现再先要能请]{0,6}一下(?:相机的|盒端的)?'
    r'深度(?:信息|数据)(?:看一(?:下)?|看看|核对一下)(?:吧|呢|啊|吗)?')
CANCEL_DISTANCE = re.compile(r'(?:算了|取消(?:这次)?测距|(?:先)?(?:不要|不用|别|不)(?:再)?(?:量|测)(?:距离)?了?)')
SAME_DISTANCE = re.compile(r'(?:那么|那(?=[它他她看现]))?(?:请问|请|麻烦)?(?:帮我|给我)?'
                           r'(?:(?:再|重新)?(?:量一下|测一下|量一量|测一测|看一下|看看))?'
                           r'(?:现在|目前)?(?:它|他|她|看|这个|那个)?(?:现在|目前|这次)?'
                           r'(?:(?:距离?|离)(?:我|镜头|相机))?(?:大约|大概|大致)?有?'
                           r'(?:多远|几米|多少米)(?:了|呢|啊|呀|吗|吧)*')
DISTANCE_QUESTION = re.compile(
    r'(?:离我|距我|距离我|离镜头|距镜头|距离镜头|离相机|还有|在我前面).{0,5}(?:多远|都远|几米|多少米)'
    r'|(?:前面|前方|眼前).*(?:多远|多少米|几米)'
    r'|(?:它|他|她|这|那).*(?:多远|多少米|几米)(?:了|呢|啊|呀|吗)?$'
    r'|(?:多远|多少米|几米)(?:了|呢|啊|呀)?$')


def visual_reference(text):
    """区分要求新画面、明确指定旧图和指代上一物体。"""
    clause = normalized(text)
    if NEW_VIEW.search(clause):
        return 'current'
    if REFER.search(clause):
        return 'history'
    return 'referent' if REFERENT.search(clause) else 'current'


def stops_speech(text, *, during_playback=False):
    if re.search(r'''["'“”‘’「」『』]''', text):
        return False
    clause = normalized(text)
    # 实听中「停止播报」曾只转成「停止播」。仅在开口时正在播音时接收这一残句。
    if during_playback and clause in ('停止播', '请停止播'):
        return True
    return bool(re.fullmatch(
        r'(?:请|麻烦)?(?:先)?(?:停止播报|停止播放|停止朗读|停止说话|不要再播了|别再说了|别播了|不要念了)(?:吧|啊)?',
        clause))


def safety_intent(text):
    # 保留引述之外的当前问题。「刚才你说……，现在能过去吗」仍优先处理通行。
    direct = re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"', '', text)
    questions = re.split(r'[，,。！？!?；;]|但是|不过|那么|(?=现在|此刻|眼下)', direct)
    choice = None
    for question in questions:
        q = normalized(question)
        if not q or MENTION.search(q) or re.search(r'他说|她说|有人说', q):
            continue
        place = PLACE.search(q)
        # 优先按提问结构识别目标，不为每种可能挡路的物体单独设规则。
        specific = re.search(r'.+(?:挡(?:住|着|到)?我(?:的)?(?:路|去路)|挡(?:住|到)我[吗么嘛]|挡不挡路|挡路(?:了)?[吗么嘛]|在我(?:要走的|的)路上)', q)
        collision = re.search(r'(?:我|我们).*(?:会不会|会)(?:碰到|撞到|撞上).+', q)
        if ((specific or collision) and not OBSTRUCTION.fullmatch(q)
                and not re.search(r'什么颜色|什么形状|为什么|怎么说|不用|不要|别查|别看|搬走',q)):
            return Intent.TARGET_PATH
        if re.search(r'如果|假如|假设', q):
            continue
        if DISTANCE_STUB.fullmatch(q):
            choice = Intent.CLARIFY_DISTANCE
            continue
        if (DISTANCE_QUESTION.search(q)
                and not re.search(r'别测|不用测|不要测|为什么|怎么测|怎么估|公里|开车|地铁|机场|高铁|走了|跑了|路程',q)):
            choice = Intent.LOCAL_DISTANCE
            continue
        if re.search(r'什么颜色|什么形状|长什么样|安全出口在哪|有没有安全出口', q) and not WALK.search(q):
            continue
        if (PASSAGE.fullmatch(q) or (place and SAFETY.search(q))
                or (WALK.search(q) and (place or re.match(r'^(?:请问|我|我们|现在|还|那|能|可)', q)))):
            return Intent.LOCAL_PASSAGE
        if OBSTRUCTION.fullmatch(q) or (BLOCK.search(q) and (
                place or re.search(r'(?:挡住|挡路|拦路|堵住).*(?:没|吗|嘛|么|呢)$', q))):
            choice = Intent.LOCAL_OBSTRUCTION
        elif (place and re.search(r'行不行|有危险|危险吗|能不能$|可以吗$', q)) or (
                BLOCK.search(q) and re.search(r'吗|嘛|没有|是不是|有没有', q)):
            choice = Intent.CLARIFY_SAFETY
    return choice


def normalized(text):
    text = unicodedata.normalize('NFKC', text).lower().strip()
    text = re.sub(r'^[\s嗯呃额哦,，、。]+', '', text)
    text = re.sub(r'^小[鹿路][\s,，、。]*', '', text)
    return ''.join(c for c in text if not c.isspace() and unicodedata.category(c)[0] != 'P')


def asks_obstruction_reason(text):
    if re.search(r'''["'“”‘’「」『』]''', text):
        return False
    return bool(re.fullmatch(
        r'(?:那|那你|你)?(?:刚才)?(?:为什么|为啥|怎么)(?:刚才)?(?:会|说)?'
        r'(?:目前|暂时|还是)?(?:无法确认|不能确认|没法确认|不确定|没法确定|无法确定|看不出来)?'
        r'(?:呢|呀|啊)?|(?:那)?(?:是什么原因|什么原因|原因是什么)(?:呢)?', normalized(text)))


def fragment(text):
    clause = normalized(text)
    return not clause or bool(re.fullmatch(r'(?:嗯|呃|额|哦|啊|的)+|(?:这|那|就)?是一[个件只把]|有一[个件只把]|眼写a'
                                         r'|(?:现在|目前)?(?:这|那)(?:两|二|三|几)?[一个呃额]*',clause))


def same_distance_question(text):
    if re.search(r'''["'“”‘’「」『』]''',text):
        return False
    clause = normalized(text)
    request = distance_label(clause)
    return bool(SAME_DISTANCE.fullmatch(request) or DISTANCE_STUB.fullmatch(request)
                or REMEASURE.fullmatch(clause) or REMEASURE_HOMOPHONE.fullmatch(clause)
                or MEASURE_REQUEST.fullmatch(clause) or asks_depth(text) or DISTANCE_NOW.fullmatch(clause))


def asks_depth(text):
    if re.search(r'''["'“”‘’「」『』]''',text):
        return False
    clause = normalized(text)
    return bool(DEPTH_REQUEST.fullmatch(clause) or PARTIAL_DEPTH_REQUEST.fullmatch(clause))


def cancels_distance(text):
    return not re.search(r'''["'“”‘’「」『』]''',text) and bool(CANCEL_DISTANCE.fullmatch(normalized(text)))


TARGET_CORRECTION = re.compile(r'^(?:我(?:问|指|说)的是|我想(?:量|测)的是|就(?:量|测)(?:一下)?|'
                               r'不是[^，,。！？!?]{1,16}?[，,]?\s*(?:而)?是)')
TARGET_POSITION = re.compile(r'^(?:正)?(?:中间|前面|旁边|左边|左侧|右边|右侧|上面|上边|下面|下边)(?:的)?'
                             r'(?:这|那)?(?:一)?(?:个|摞|堆|件|把)?(?:的)?')
TARGET_RELATIVE = re.compile(r'^(?:(?:靠前|靠后|靠窗|靠门|靠墙|最前面|最后面|'
                             r'(?:(?:距离?|离)(?:我|镜头|相机))?最[近远])(?:的)?'
                             r'(?:这|那)?(?:一)?(?:个|把|件|只)?|第[一二三四五12345](?:个|把|件|只))(?:的)?')
TARGET_COUNT = re.compile(r'^(?:这|那)?[一两二三四几1-9](?:个|件|把|只|摞)')
TARGET_HOMOPHONES = {'意子':'椅子','纸项':'纸箱'}
REQUEST_PREFIX = re.compile(r'^(?:那么|那)?(?:(?:麻烦|请问|请)?(?:你|您)?(?:再)?'
                            r'(?:帮我|给我|看一看|看一下|看看|量一下|测一下|查一下)|'
                            r'(?:麻烦|请问|请)(?:你|您)?|正前方|眼前)')
MEASURABLE_CHAIR = re.compile(r'^(?:那么|那)?(?:现在)?(?:到底)?(?:'
                              r'(?:能|可以)(?:量|测)(?:出来|出|到)?(?:距离)?的是[哪那](?:一)?把(?:椅子|办公椅)|'
                              r'(?:有)?[哪拿](?:一)?把(?:椅子|办公椅)(?:的距离)?(?:能不能|可不可以|能|可以)'
                              r'(?:量|测)(?:得)?(?:出来|出|到)?(?:距离)?)'
                              r'[呢呀啊吗]?$')
NEAREST_CHAIR = re.compile(r'^(?:(?:距离?|离)(?:我|镜头|相机))?最近(?:的)?(?:(?:那|这)?(?:一)?把)?(?:办公)?椅子?$')
WHICH_CHAIR_NEAREST = re.compile(r'(?:哪(?:一)?把(?:办公)?椅子?(?:距离?|离)(?:我|镜头|相机)最近|'
                                r'(?:(?:距离?|离)(?:我|镜头|相机))?最近的(?:办公)?椅子?是哪(?:一)?把)[呢呀啊]?')


def distance_label(text):
    """拆下说话对象、礼貌用语和查看动作，保留目标、否定及位置限定。"""
    while match := REQUEST_PREFIX.match(text):
        text = text[match.end():]
    return text


def asks_measurable_chair(text, *, chair_context=False):
    if re.search(r'''["'“”‘’「」『』]''',text):
        return False
    clause = distance_label(normalized(text))
    if chair_context:
        # 同一句合成普通话被实际转成过“雷把椅子可以测出来呢”。只在椅子话题中核对完整问距句。
        if clause.startswith(('雷把椅子','雷把办公椅')):
            clause = '哪' + clause[1:]
        clause = re.sub(r'([哪那拿](?:一)?把)(?!椅子|办公椅)',r'\1椅子',clause,count=1)
    return bool(MEASURABLE_CHAIR.fullmatch(clause))


def asks_nearest_chair(text):
    if re.search(r'''["'“”‘’「」『』]''',text):
        return False
    clause=distance_label(normalized(text))
    return bool(WHICH_CHAIR_NEAREST.fullmatch(clause) or NEAREST_CHAIR.fullmatch(clause.rstrip('呢呀啊')))


def chair_context_for(subject):
    return subject.endswith(('椅','椅子')) or asks_measurable_chair(subject)


def pending_chair_mode(subject):
    if NEAREST_CHAIR.fullmatch(subject):
        return 'nearest'
    return 'available' if asks_measurable_chair(subject) else ''


def target_selection(text, scene, *, explicitly_named=False):
    """答复澄清时保留完整方位，并把明确更正中的新目标交给定位。"""
    if re.search(r'''["'“”‘’「」『』]''', text):
        return None
    clause = normalized(text)
    correction = TARGET_CORRECTION.match(clause)
    if correction:
        clause = clause[correction.end():]
    clause = distance_label(clause) if explicitly_named else clause
    chosen = re.sub(r'[呢呀啊吧]$', '', clause)
    if not chosen or re.search(r'什么|怎么|为什么|哪|多少|多远|几米|吗|不要|不用|别|如果|能不能|调音量',chosen):
        return None
    position = TARGET_POSITION.match(chosen)
    noun = chosen[position.end():] if position else chosen
    relative = TARGET_RELATIVE.match(noun)
    if relative:
        noun = noun[relative.end():]
    if (position or relative) and noun in ('','物体','东西'):
        return chosen, ''
    stack = re.match(r'^(?:这|那)?(?:一整|整|一)?[摞堆]',noun)
    if stack:
        noun = noun[stack.end():]
        if not noun:
            return chosen, ''
    noun = TARGET_COUNT.sub('',re.sub(r'^(?:就是|那个|这个)', '', noun))
    if noun in TARGET_HOMOPHONES and chosen.endswith(noun):
        return chosen[:-len(noun)]+TARGET_HOMOPHONES[noun], TARGET_HOMOPHONES[noun]
    if correction and not position:
        # 如“靠窗那把椅子”。定位保留原话，核对名字时只用量词后明确说出的物体名。
        qualified = re.fullmatch(r'.{1,8}[那这][个把摞件台只辆](.{1,9})',noun)
        if qualified:
            noun = qualified[1]
    if (correction or re.match(r'^(?:就是|那个|这个)',chosen)) and re.fullmatch(r'[\u4e00-\u9fff]{1,14}',chosen):
        return chosen, noun
    if noun in ('纸箱','箱子','椅子','办公椅','桌子','凳子','推车','行李箱','花盆','垃圾桶','柜子','柱子','自行车'):
        return chosen, noun
    if re.search(r'你|您|[他她它]|帮我|看一下|量一下|测一下|能不能|可以',noun):
        return None
    if explicitly_named and re.fullmatch(r'[\u4e00-\u9fffA-Za-z0-9]{2,16}',noun):
        return chosen, noun
    return (chosen,noun) if 2 <= len(noun) <= 8 and noun in scene and not re.search(r'就是|一个|旁边|眼前',noun) else None


def clear_interruption(text, volume_context=False):
    """说话起点仅开始识别。等语义明确后才打断正在生成或播放的普通云端回答。"""
    if fragment(text):
        return False
    decision = classify(text,volume_context,during_playback=True)
    if decision.intent not in (Intent.CLOUD_CHAT,Intent.CLOUD_VISION):
        return True
    clause=normalized(text)
    return bool(re.match(r'^(?:嗯[，,\s]*)?小[鹿路]',text.strip()) or
                re.search(r'什么|为什么|怎样|怎么|哪|多少|几|多远|吗|呢|能否|有没有|是不是',clause) or
                re.match(r'^(?:请|帮我|给我|讲个|说说|看看|再看|重新看|我想问|告诉我)',clause))


def target_name_answer(text, scene):
    return target_selection(text,scene) is not None


def classify(text, volume_context=False, *, during_playback=False, obstruction_context=False, target_context=False,
             distance_context=False, chair_context=False):
    clause = normalized(text)
    visual = bool(VISION.search(clause) or re.search(r'重新看|再看|再拍|上一张图', clause)
                  or (NEW_VIEW.search(clause) and CURRENT_OBJECT.search(clause) and VISIBLE_CHANGE.search(clause)))
    has_volume = bool(VOLUME_WORD.search(clause))
    if stops_speech(text, during_playback=during_playback):
        return Decision(Intent.STOP_SPEECH)
    if obstruction_context and asks_obstruction_reason(text):
        return Decision(Intent.EXPLAIN_OBSTRUCTION)
    if asks_measurable_chair(text,chair_context=chair_context) or asks_nearest_chair(text):
        return Decision(Intent.LOCAL_DISTANCE)
    safety = safety_intent(text)
    if safety is not None:
        if safety == Intent.CLARIFY_DISTANCE and target_context and DISTANCE_STUB.fullmatch(clause):
            return Decision(Intent.LOCAL_DISTANCE)
        return Decision(safety)
    # 指明现场文字的直接朗读请求需要当前图。朗读上一句话等对话保留原路径。
    if READ_PRINT.fullmatch(clause) and not re.search(r'''["'“”‘’「」『』]''',text):
        return Decision(Intent.CLOUD_VISION)
    if MENTION.search(clause) or re.search(r'^(?:如果|假如|假设)', clause):
        return Decision(Intent.CLOUD_CHAT)
    if not re.search(r'''["'“”‘’「」『』]''', text):
        # 当前实物的可测性不交给闲聊。剩余的含混说法先问清，区别于摸、拿椅子等日常动作。
        if ((re.search(r'椅子|办公椅',clause) or (chair_context and re.search(r'[哪拿那这]把',clause)))
                and re.search(r'(?:量|测)(?:得|不)?(?:出(?:来)?|到)(?:距离)?[吗呢呀啊]?$',clause)
                and not re.search(r'颜色|温度|重量|高度|长度|怎么|为什么|不要|不用',clause)):
            return Decision(Intent.CLARIFY_DISTANCE)
        if (target_context and re.fullmatch(r'(?:那|这)?(?:里|边|旁边)?(?:的)?空间(?:也)?(?:够吗|够不够|够不够走)[呢啊]?',clause)):
            return Decision(Intent.LOCAL_PASSAGE)
        if MEASURE_REQUEST.fullmatch(clause) or asks_depth(text):
            return Decision(Intent.LOCAL_DISTANCE if target_context else Intent.CLARIFY_DISTANCE)
        if target_context and UNCLEAR_MEASURE.fullmatch(clause):
            return Decision(Intent.CLARIFY_DISTANCE)
        if REMEASURE.fullmatch(clause):
            return Decision(Intent.LOCAL_DISTANCE if distance_context else Intent.CLARIFY_DISTANCE)
        # 实跑时“再量一次”会被写成“再亮一次”，仅刚报出距离的同目标追问允许这一读法。
        if distance_context and (DISTANCE_NOW.fullmatch(clause) or REMEASURE_HOMOPHONE.fullmatch(clause)):
            return Decision(Intent.LOCAL_DISTANCE)
    if clause in ('眼睛有什么','眼睛前有什么'):
        return Decision(Intent.CLOUD_VISION)
    if REFER.search(clause) and re.search(r'图|画面|颜色|样子|什么|哪里', clause) and not MENTION.search(clause):
        return Decision(Intent.CLOUD_VISION)
    if META.search(clause) or re.match(r'^[“"「『\']', text.strip()):
        return Decision(Intent.CLOUD_VISION if visual else Intent.CLOUD_CHAT)
    if clause in ('停止播', '请停止播'):
        return Decision(Intent.CLARIFY_ACTION)
    for direction, pattern in FULL_VOLUME.items():
        if pattern.fullmatch(clause) or (volume_context and SHORT_VOLUME[direction].fullmatch(clause)):
            return Decision(direction, 'volume', -8 if direction == Intent.VOLUME_DOWN else 8)
    if has_volume and NEGATION.search(clause):
        # “不想调低，调高一点”存在复合用意，请用户只确认一个动作。
        opposite = bool(re.search(r'(?:还是|改成|但|而是|然后|再调|请调)', clause))
        return Decision(Intent.CLARIFY_VOLUME if opposite else Intent.KEEP_VOLUME)
    if any(pattern.fullmatch(clause) for pattern in SHORT_VOLUME.values()):
        return Decision(Intent.CLARIFY_ACTION)
    # 短促的「低一点」在实体麦克风上曾变成「第一」。不能因此确认方向或交给千问答应操作。
    if volume_context and clause in ('第一', '第一点', '低一', '高一', '地一点', '底一点','高','低','大','小'):
        return Decision(Intent.CLARIFY_VOLUME)
    if has_volume and (clause == '音量' or re.search(r'调|太|高|低|大|小|升|降|一点|一些', clause)):
        return Decision(Intent.CLARIFY_VOLUME)
    if OTHER_ACTION.fullmatch(clause):
        return Decision(Intent.CLARIFY_ACTION)
    return Decision(Intent.CLOUD_VISION if visual else Intent.CLOUD_CHAT)


class IntentRouter:
    def __init__(self):
        self.volume_until = 0.0
        self.distance_until = 0.0

    def choose(self, text, *, during_playback=False, obstruction_context=False, target_context=False, chair_context=False):
        now = time.monotonic()
        return classify(text, now < self.volume_until, during_playback=during_playback,
                        obstruction_context=obstruction_context,target_context=target_context,
                        distance_context=target_context and now < self.distance_until,chair_context=chair_context)

    def update(self, decision, volume_acknowledged=False):
        self.distance_until = 0.0
        if volume_acknowledged or decision.intent == Intent.CLARIFY_VOLUME:
            self.volume_until = time.monotonic() + 30
        else:
            self.volume_until = 0.0
