"""固定教室实验的有限 WAV 适配；只报播放器进程事实，不表示用户已听到。"""

import json
from pathlib import Path
import re
import subprocess
import threading
import time
import wave


PHRASES = ('started', 'narrow', 'blocked', 'unknown', 'candidate',
           'restored', 'paused', 'resumed', 'ended')
OPTIONAL_PHRASES = ('checking', 'look_down', 'look_side', 'look_exit', 'look_ahead', 'view_changing', 'view_received',
                    'ground_seen', 'ground_blocked', 'ground_restored',
                    'surface_left', 'surface_center', 'surface_right') + tuple(
                        f'surface_{side}_{distance}' for side in ('left','center','right')
                        for distance in ('near','1','2','3','4','5'))


class VoiceSemantics:
    """只对声音做语义锁存；画面原状态、空间阈值和原500ms期限不变。"""

    def __init__(self, player, epoch):
        self.player = player
        self.epoch = epoch
        self.last_seq = -1
        self.last_observed_ns = -1
        self.raw_deadline_ns = -1
        self.positive_deadline_ns = -1
        self.restored_output_open = False
        self.unknown_count = 0
        self.unknown_latched = False
        self.candidate_start_ns = None
        self.had_risk = False
        self.risk_phrase = None
        self.risk_deadline_ns = -1
        self.restored_active = False
        self.recovery_restored_started = False
        self.recovery_restored_interrupted = False
        self.restored_attempts = 0
        self.restored_completed = False
        self.restored_request_seq = -1

    def audio_event(self, row):
        """以播放器终态确认交付；请求或起播都不算完成。"""
        if (row.get('sourceEpoch') != self.epoch or row.get('phrase') != 'restored'
                or self.restored_request_seq < 0
                or row.get('sourceSeq', -1) < self.restored_request_seq):
            return
        if row.get('state') == 'completed':
            self.restored_completed = True
            self.restored_output_open = False
        elif row.get('state') in ('cancelled', 'error'):
            self.recovery_restored_interrupted = True
            self.restored_output_open = False

    def tick(self, now_ns):
        if self.risk_deadline_ns > 0 and now_ns >= self.risk_deadline_ns:
            self.player.cancel('已确认风险原期限到期', reset_segment=True)
            self.risk_phrase = None
            self.risk_deadline_ns = -1
        if self.positive_deadline_ns > 0 and now_ns >= self.positive_deadline_ns:
            if self.restored_output_open:
                self.player.cancel('正向证据到期，停止恢复音', reset_segment=True)
                self.recovery_restored_interrupted = True
                self.restored_output_open = False
            self.positive_deadline_ns = -1
        if self.raw_deadline_ns > 0 and now_ns >= self.raw_deadline_ns:
            self.player.cancel('连续观察断流或到期', reset_segment=True)
            if self.recovery_restored_started:
                self.recovery_restored_interrupted = True
            self.raw_deadline_ns = -1
            self.positive_deadline_ns = -1
            self.restored_output_open = False
            self.candidate_start_ns = None
            self.unknown_count = 0
            self.unknown_latched = False
            self.risk_phrase = None
            self.risk_deadline_ns = -1
            self.restored_active = False
            self.had_risk = False

    def observe(self, *, state, text, epoch, seq, observed_ns, now_ns, deadline_ns,
                recovery_trend=None, source_deadline_ns=None, occlusion_event=None,
                gap_evidence=None):
        if epoch != self.epoch or seq <= self.last_seq or observed_ns <= self.last_observed_ns:
            return
        raw_deadline = observed_ns + 500_000_000
        if source_deadline_ns is not None and source_deadline_ns != raw_deadline:
            return
        if now_ns >= raw_deadline or deadline_ns > raw_deadline:
            self.tick(now_ns)
            return
        if self.raw_deadline_ns > 0 and observed_ns >= self.raw_deadline_ns:
            self.tick(observed_ns)
        self.last_seq, self.last_observed_ns = seq, observed_ns
        self.raw_deadline_ns = raw_deadline
        self.tick(now_ns)
        gap_reason = gap_evidence.get('reason') if gap_evidence is not None else None
        if (state in ('blocked', '新增遮挡') and gap_evidence is not None
                and gap_reason not in ('narrow', 'occlusion')):
            # 保持态沿用此前真实风险的原期限；新帧只说明仍需停下，不续音或生成新遮挡。
            self.candidate_start_ns = None
            self.restored_active = False
            return
        if state in ('blocked', '新增遮挡'):
            phrase = ('narrow' if gap_reason == 'narrow' else 'blocked' if gap_reason == 'occlusion'
                      else 'narrow' if '变窄' in text else 'blocked')
            new_risk = self.risk_phrase is None
            self.candidate_start_ns = None
            self.unknown_count = 0
            self.unknown_latched = False
            self.restored_active = False
            self.had_risk = True
            self.risk_phrase = phrase
            self.risk_deadline_ns = raw_deadline
            if new_risk:
                self.recovery_restored_started = False
                self.recovery_restored_interrupted = False
            self.restored_output_open = False
            self.positive_deadline_ns = -1
            self.player.request(phrase, epoch, seq, raw_deadline)
            return
        if self.risk_phrase is not None:
            self.player.cancel('风险依据已撤销', reset_segment=True)
            self.risk_phrase = None
            self.risk_deadline_ns = -1
        if state in ('unknown', '待确认'):
            self.candidate_start_ns = None
            self.restored_active = False
            if self.recovery_restored_started:
                self.recovery_restored_interrupted = True
                self.restored_output_open = False
                self.positive_deadline_ns = -1
            if not self.unknown_latched:
                self.unknown_count += 1
                if self.unknown_count == 1:
                    self.player.cancel('可见依据暂失，撤旧提示', reset_segment=True)
                if self.unknown_count >= 3:
                    self.unknown_latched = True
            if self.unknown_latched:
                self.player.request('unknown', epoch, seq, raw_deadline)
            return
        if state == 'candidate':
            if occlusion_event is not None:
                if not self.unknown_latched:
                    self.unknown_count = 0
                if (occlusion_event['restored_semantic_request_only']
                        and occlusion_event['b_visible_gap_reappeared']
                        and not self.restored_completed
                        and self.restored_attempts < 3):
                    if self.unknown_latched:
                        self.player.cancel('新鲜图像空隙解除未知', reset_segment=True)
                        self.unknown_latched = False
                    self.unknown_count = 0
                    if self.restored_attempts:
                        if not self.player.rearm('restored', epoch):
                            return
                    self.restored_attempts += 1
                    self.restored_request_seq = seq
                    self.recovery_restored_started = True
                    self.recovery_restored_interrupted = False
                    self.restored_output_open = True
                    self.positive_deadline_ns = raw_deadline
                    self.player.request('restored', epoch, seq, raw_deadline)
                elif self.restored_output_open and occlusion_event['b_visible_gap_reappeared']:
                    self.positive_deadline_ns = raw_deadline
                    self.player.request('restored', epoch, seq, raw_deadline)
                elif self.unknown_latched:
                    # 恢复句的防重播锁不阻止新一段未知提醒按原帧续期。
                    self.player.request('unknown', epoch, seq, raw_deadline)
                return
            if recovery_trend is not None:
                if not self.unknown_latched:
                    self.unknown_count = 0
                if (recovery_trend['ready_new_vote'] and now_ns < deadline_ns and
                        not self.recovery_restored_interrupted):
                    if self.unknown_latched:
                        self.player.cancel('新合格恢复票解除未知', reset_segment=True)
                        self.unknown_latched = False
                    self.recovery_restored_started = True
                    self.restored_output_open = True
                    self.positive_deadline_ns = deadline_ns
                    self.player.request('restored', epoch, seq, deadline_ns)
                elif self.unknown_latched and not self.recovery_restored_started:
                    self.player.request('unknown', epoch, seq, raw_deadline)
                return
            if not self.unknown_latched:
                self.unknown_count = 0
            if self.candidate_start_ns is None:
                self.candidate_start_ns = observed_ns
            if observed_ns - self.candidate_start_ns < 2_000_000_000:
                # 短暂候选仍沿用已锁存的未知语义，同一新帧只维持原声音。
                if self.unknown_latched:
                    self.player.request('unknown', epoch, seq, raw_deadline)
                return
            if self.unknown_latched:
                self.player.cancel('连续候选已解锁未知', reset_segment=True)
                self.unknown_latched = False
            self.unknown_count = 0
            if self.had_risk:
                self.restored_active = True
                self.had_risk = False
            if self.restored_active:
                self.player.request('restored', epoch, seq, deadline_ns)
            return
        # 建参考等非观察状态只撤旧观察音，不生成新内容。
        self.candidate_start_ns = None
        self.unknown_count = 0
        if self.unknown_latched or self.risk_phrase or self.restored_active:
            self.player.cancel('观察状态改变', reset_segment=True)
        self.unknown_latched = False
        self.risk_phrase = None
        self.risk_deadline_ns = -1
        self.restored_active = False


def bluetooth_sink(mac, dump):
    """仅接受唯一且有 MAC 证据的 Audio/Sink；不回落默认/HDMI。"""
    wanted = re.sub(r'[^0-9a-f]', '', mac.lower())
    if len(wanted) != 12 or not isinstance(dump, list):
        raise ValueError('蓝牙MAC或PipeWire快照无效')
    found = []
    for item in dump:
        if not isinstance(item, dict) or item.get('type') != 'PipeWire:Interface:Node':
            continue
        props = item.get('info', {}).get('props', {}) if isinstance(item, dict) else {}
        if props.get('media.class') != 'Audio/Sink':
            continue
        profile = str(props.get('api.bluez5.profile') or props.get('bluez5.profile') or '').lower()
        if profile != 'a2dp-sink':
            continue
        identity = ' '.join(str(props.get(key, '')) for key in
                            ('node.name', 'device.name', 'bluez5.address',
                             'api.bluez5.address', 'device.description'))
        if wanted not in re.sub(r'[^0-9a-f]', '', identity.lower()):
            continue
        serial = props.get('object.serial')
        if str(serial).isdigit() and int(serial) > 0:
            found.append(str(serial))
    if len(found) != 1:
        raise ValueError(f'匹配蓝牙Audio/Sink数量为{len(found)}，要求唯一')
    return found[0]


def resolve_sink(mac):
    output = subprocess.run(['pw-dump'], capture_output=True, text=True,
                            timeout=1.2, check=True)
    return bluetooth_sink(mac, json.loads(output.stdout))


class ClassroomAudio:
    """单播放器、单待播状态；业务线程只投递/取消，查路由和播放在工作线程。"""

    def __init__(self, *, session, mode, config, emit, replay_audio=False,
                 clock=time.monotonic_ns, resolve=resolve_sink, spawn=subprocess.Popen):
        self.session, self.mode, self.emit = session, mode, emit
        self.clock, self.resolve, self.spawn = clock, resolve, spawn
        self.lock = threading.RLock()
        self.pending = None
        self.resolving = None
        self.active = None
        self.active_key = None
        self.active_timeout_ns = None
        self.cancel_reason = None
        self.last_key = None
        self.last_source_seq = -1
        self.highest_epoch = -1
        self.attempted_keys = set()
        self.closed = False
        self.serial = 0
        self.generation = 0
        self.config = None
        if config is not None and (mode == 'live' or replay_audio):
            data = json.loads(Path(config).read_text(encoding='utf-8'))
            assets = Path(data.get('assets_dir', ''))
            mac = data.get('bluetooth_mac', '')
            volume = data.get('volume', .65)
            if (data.get('schema') != 'classroom-audio.v1'
                    or not re.fullmatch(r'(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}', mac)
                    or type(volume) not in (float, int) or not 0 < volume <= 1
                    or not assets.is_dir()):
                raise ValueError('教室音频配置、蓝牙MAC、音量或WAV目录无效')
            phrases = json.loads((assets / 'phrases.json').read_text(encoding='utf-8'))
            if any(not (assets / (key + '.wav')).is_file() or not isinstance(phrases.get(key), str)
                   for key in PHRASES):
                raise ValueError('固定提示WAV或文字不完整')
            self.config = {'assets': assets, 'mac': mac, 'volume': float(volume),
                           'phrases': phrases}
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        if self.config is None:
            self._event('disabled', '', '', 0, 0, '未启用音频或回放默认静音')

    def _event(self, state, phrase, text, epoch, seq, reason=None, exit_code=None,
               source_seq=None):
        with self.lock:
            self.serial += 1
            serial = self.serial
        row = {'kind': 'audio', 'session': self.session, 'mode': self.mode,
               'sourceEpoch': epoch, 'seq': serial, 'state': state,
               'phrase': phrase, 'text': text, 'boxNs': self.clock()}
        if reason is not None:
            row['reason'] = reason
        if exit_code is not None:
            row['exitCode'] = exit_code
        if source_seq is not None:
            row['sourceSeq'] = source_seq
        self.emit(row)

    def request(self, phrase, epoch, source_seq, deadline_ns=None):
        if self.config is None or phrase not in PHRASES + OPTIONAL_PHRASES:
            return
        if (phrase in OPTIONAL_PHRASES and (phrase not in self.config['phrases']
                or not (self.config['assets'] / (phrase + '.wav')).is_file())):
            return
        key = (phrase, epoch)
        with self.lock:
            if (self.closed or epoch < self.highest_epoch
                    or (deadline_ns is not None and self.clock() >= deadline_ns)):
                return
            self.highest_epoch = epoch
            if key == self.last_key:
                if source_seq <= self.last_source_seq:
                    return
                self.last_source_seq = source_seq
                if self.active_key and self.active_key[:2] == key:
                    old = self.active_key
                    self.active_key = (phrase, epoch, source_seq, deadline_ns, old[4])
                elif self.pending and self.pending[:2] == key:
                    old = self.pending
                    self.pending = (phrase, epoch, source_seq, deadline_ns, old[4])
                elif self.resolving and self.resolving[:2] == key:
                    old = self.resolving
                    self.resolving = (phrase, epoch, source_seq, deadline_ns, old[4])
                elif key not in self.attempted_keys:
                    self.generation += 1
                    self.pending = (phrase, epoch, source_seq, deadline_ns, self.generation)
                return
            self.last_key = key
            self.last_source_seq = source_seq
            self.generation += 1
            self.pending = (phrase, epoch, source_seq, deadline_ns, self.generation)
            self._terminate('状态切换')

    def rearm(self, phrase, epoch):
        """只由已重新取得证据的语义层调用；完播去重仍由该层负责。"""
        key = (phrase, epoch)
        with self.lock:
            if (self.closed or (self.active_key and self.active_key[:2] == key)
                    or (self.pending and self.pending[:2] == key)
                    or (self.resolving and self.resolving[:2] == key)):
                return False
            self.attempted_keys.discard(key)
            if self.last_key == key:
                self.last_key = None
                self.last_source_seq = -1
            return True

    def _terminate(self, reason):
        if self.active is not None and self.active.poll() is None:
            self.cancel_reason = reason
            self.active.terminate()

    def cancel(self, reason, *, reset_segment=False):
        with self.lock:
            self.generation += 1
            self.pending = None
            self.resolving = None
            if reset_segment:
                self.last_key = None
                self.last_source_seq = -1
            self._terminate(reason)

    def expire(self, now_ns):
        with self.lock:
            if self.pending and self.pending[3] is not None and now_ns >= self.pending[3]:
                self.pending = None
            if self.resolving and self.resolving[3] is not None and now_ns >= self.resolving[3]:
                self.resolving = None
            if self.active_key and self.active_key[3] is not None and now_ns >= self.active_key[3]:
                self._terminate('原观察到期')

    def _run(self):
        while True:
            with self.lock:
                if self.closed and self.active is None:
                    return
                if self.active_key and self.active_key[3] is not None and self.clock() >= self.active_key[3]:
                    self._terminate('原观察到期')
                if self.active is not None and self.active_timeout_ns is not None and self.clock() >= self.active_timeout_ns:
                    self._terminate('播放超时')
                proc, active = self.active, self.active_key
            if proc is not None:
                code = proc.poll()
                if code is None:
                    time.sleep(.01)
                    continue
                with self.lock:
                    reason = self.cancel_reason
                    self.active = self.active_key = self.cancel_reason = None
                    self.active_timeout_ns = None
                phrase, epoch, source_seq, _, _ = active
                state = ('error' if reason == '播放超时' else 'cancelled' if reason
                         else 'completed' if code == 0 else 'error')
                self._event(state, phrase, self.config['phrases'][phrase], epoch, source_seq,
                            reason, code, source_seq=source_seq)
                continue
            with self.lock:
                item = self.pending
                self.pending = None
                self.resolving = item
            if item is None:
                time.sleep(.01)
                continue
            phrase, epoch, source_seq, deadline, generation = item
            if deadline is not None and self.clock() >= deadline:
                with self.lock:
                    if self.resolving and self.resolving[4] == generation:
                        self.resolving = None
                continue
            try:
                target = self.resolve(self.config['mac'])
                with self.lock:
                    latest = self.resolving
                    self.resolving = None
                    if self.closed or self.pending or self.generation != generation or latest is None:
                        continue
                phrase, epoch, source_seq, deadline, generation = latest
                if deadline is not None and self.clock() >= deadline:
                    continue
                wav = self.config['assets'] / (phrase + '.wav')
                with wave.open(str(wav), 'rb') as source:
                    duration_s = source.getnframes() / source.getframerate()
                command = ['pw-play', '--target', target, '--properties',
                           '{ node.dont-fallback=true node.dont-reconnect=true }',
                           '--volume', str(self.config['volume']), str(wav)]
                with self.lock:
                    if (self.closed or self.pending or self.generation != generation
                            or deadline is not None and self.clock() >= deadline):
                        continue
                    proc = self.spawn(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.active, self.active_key = proc, latest
                    self.active_timeout_ns = self.clock() + int((duration_s + 2.0) * 1e9)
                    self.cancel_reason = None
                    self.attempted_keys.add((phrase, epoch))
                    if self.closed or self.generation != generation:
                        self._terminate('状态已撤销')
                self._event('started', phrase, self.config['phrases'][phrase], epoch, source_seq,
                            source_seq=source_seq)
            except (OSError, ValueError, wave.Error, subprocess.SubprocessError) as error:
                with self.lock:
                    self.resolving = None
                    if self.closed or self.generation != generation:
                        continue
                    self.attempted_keys.add((phrase, epoch))
                self._event('error', phrase, self.config['phrases'][phrase], epoch, source_seq,
                            str(error), source_seq=source_seq)

    def close(self, reason='本轮结束'):
        with self.lock:
            self.generation += 1
            self.pending = None
            self.resolving = None
            self.closed = True
            self._terminate(reason)
        self.worker.join(timeout=.8)
        with self.lock:
            proc = self.active
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                pass
        self.worker.join(timeout=.4)
