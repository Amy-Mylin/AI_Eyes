"""阶段一告知策略。仅消费当前障碍事实，不产生行走许可。"""


class NoticePolicy:
    def __init__(self):
        self.identity = None
        self.announced = set()
        self.last_time = -1
        self.retired = set()

    def update(self, fact, *, object_id, now_ns, name=None):
        identity = (fact.get('session'), fact.get('sourceEpoch'))
        if identity in self.retired:
            return dict(state='unknown', text=None, object_id=object_id,
                        sourceRef=fact.get('sourceRef'), movementPermission=False)
        if identity != self.identity:
            if self.identity is not None:
                self.retired.add(self.identity)
            self.identity = identity
            self.announced.clear()
            self.last_time = -1
        stamp = fact.get('observedNs')
        valid = (isinstance(stamp, int) and stamp > self.last_time
                 and stamp <= now_ns < (fact.get('deadlineNs') or 0))
        if isinstance(stamp, int):
            self.last_time = max(self.last_time, stamp)
        state = fact.get('status') if valid else 'unknown'
        text = None
        key = object_id if state == 'blocked' else state
        if valid and state=='unknown' and fact.get('quiet_unknown'):
            key='unconfirmed'
        if state == 'blocked' and object_id and key not in self.announced:
            label = self.accept_name(fact, object_id, name, now_ns)
            text = f'前方有{label}。' if label else '前方有障碍物。'
        elif key == 'unknown' and 'unknown' not in self.announced:
            if fact.get('reason') != '积累三组独立新观察':
                text = '当前看不清前方。'
        if state=='blocked':
            self.announced.discard('unknown')
        return dict(state=state, text=text, object_id=object_id,
                    delivery_key=key,
                    sourceRef=fact.get('sourceRef'), movementPermission=False)

    @staticmethod
    def accept_name(fact, object_id, name, now_ns):
        if not name or name.get('object_id') != object_id:
            return None
        if (name.get('sourceRef') != fact.get('sourceRef')
                or not name.get('associated') or not name.get('reliable')
                or now_ns >= name.get('deadlineNs', 0)):
            return None
        # 先验通过的名称表；开放模型的新名称须先由适配层校验。
        return {'chair': '椅子', 'cardboard box': '箱子'}.get(name.get('label'))

    def delivered(self, object_id):
        self.announced.add(object_id)
