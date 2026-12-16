"""联网版候选的本地佩戴者档案。模板、比对与选人均在计算盒内完成。"""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import threading
import time
import wave

import numpy as np

from config import FIXED, WORK


PROFILE_DIR = WORK / 'data' / 'wearer_voice'
SETTINGS = FIXED / 'wearer_voice.json'
RATE = 16000
MIN_SPEECH_MS = 800
MAX_SAMPLES = 5


def unit_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not 2 <= len(vector) <= 4096 or not np.isfinite(vector).all():
        raise ValueError('声纹特征维度或数值无效')
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError('声纹特征为空')
    return vector / length


@dataclass(frozen=True)
class Selection:
    person: str
    revision: int
    model: str
    reference: np.ndarray


class Profiles:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('声纹档案目录须为盒端当前用户私有目录')
        self.path = folder / 'profiles.sqlite3'
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError('声纹档案文件权限无效')
        finally:
            os.close(fd)
        with closing(self.connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS profiles '
                       '(person TEXT PRIMARY KEY, model TEXT NOT NULL, dimension INTEGER NOT NULL, '
                       'sample_count INTEGER NOT NULL, reference BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS selection '
                       '(slot INTEGER PRIMARY KEY CHECK(slot=1), person TEXT REFERENCES profiles(person), revision INTEGER NOT NULL)')
            db.execute('INSERT OR IGNORE INTO selection VALUES (1,NULL,0)')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.execute('PRAGMA foreign_keys=ON')
        return db

    def register(self, person, model, embeddings, *, replace=False):
        if not isinstance(person, str) or person != person.strip() or not (1 <= len(person) <= 40) or not person.isprintable():
            raise ValueError('请输入有效的档案名称')
        if not model or not 1 <= len(embeddings) <= MAX_SAMPLES:
            raise ValueError('每份档案需有一至五段同一模型的声纹特征')
        reference = unit_vector(np.mean(np.stack([unit_vector(v) for v in embeddings]), axis=0))
        fields = (model, len(reference), len(embeddings), reference.astype('<f4').tobytes(), person)
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            exists = db.execute('SELECT 1 FROM profiles WHERE person=?', (person,)).fetchone()
            if exists and not replace:
                raise ValueError('同名档案已存在')
            identical = db.execute(
                'SELECT 1 FROM profiles WHERE person<>? AND model=? AND dimension=? AND reference=?',
                (person,model,len(reference),fields[3])).fetchone()
            if identical:
                raise ValueError('相同模板已登记在另一档案中，无法区分这两份档案')
            if exists:
                db.execute('UPDATE profiles SET model=?,dimension=?,sample_count=?,reference=? WHERE person=?', fields)
                db.execute('UPDATE selection SET revision=revision+1 WHERE slot=1 AND person=?', (person,))
            else:
                db.execute('INSERT INTO profiles(model,dimension,sample_count,reference,person) VALUES (?,?,?,?,?)', fields)

    def select(self, person):
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM profiles WHERE person=?', (person,)).fetchone():
                raise ValueError('指定的佩戴者档案不存在')
            db.execute('UPDATE selection SET person=?,revision=revision+1 WHERE slot=1 AND person IS NOT ?', (person, person))

    def names(self):
        with closing(self.connect()) as db:
            return [r[0] for r in db.execute('SELECT person FROM profiles ORDER BY person')]

    def current(self):
        with closing(self.connect()) as db:
            row = db.execute('SELECT p.person,s.revision,p.model,p.dimension,p.reference FROM selection s '
                             'JOIN profiles p ON p.person=s.person WHERE s.slot=1').fetchone()
        if row is None:
            return None
        person, revision, model, dimension, data = row
        reference = unit_vector(np.frombuffer(data, dtype='<f4'))
        if len(reference) != dimension:
            raise ValueError('佩戴者档案已损坏')
        reference.setflags(write=False)
        return Selection(person, revision, model, reference)

    def still_current(self, item):
        with closing(self.connect()) as db:
            return item is not None and db.execute('SELECT person,revision FROM selection WHERE slot=1').fetchone() == (item.person, item.revision)


class LocalEncoder:
    def __init__(self, model_path):
        if str(WORK / 'deps') not in sys.path:
            sys.path.insert(0, str(WORK / 'deps'))
        import sherpa_onnx
        model_path = Path(model_path)
        with model_path.open('rb') as f:
            self.model_id = 'sha256:' + hashlib.file_digest(f,'sha256').hexdigest()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path), num_threads=2, provider='cpu', debug=False)
        if not cfg.validate():
            raise ValueError('盒端声纹模型配置无效')
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dimension = self.extractor.dim

    def embed(self, pcm):
        data = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        if data.size == 0 or float(np.ptp(data)) <= 2/32768:
            raise ValueError('无可用的声音变化')
        stream = self.extractor.create_stream()
        stream.accept_waveform(RATE, data)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            raise ValueError('本段语音太短，无法提取声纹')
        return unit_vector(self.extractor.compute(stream))


@dataclass(frozen=True)
class Verification:
    profile: Selection | None
    status: str
    elapsed_ms: float


@dataclass(frozen=True)
class VoiceCheck:
    future: Future
    abandoned: threading.Event

    def cancel(self):
        self.abandoned.set()
        self.future.cancel()


class WearerGate:
    def __init__(self, profiles, encoder, threshold, *, window_threshold=None):
        if not 0 < threshold < 1:
            raise ValueError('声纹阈值必须在 0 和 1 之间')
        self.profiles, self.encoder, self.threshold = profiles, encoder, threshold
        self.window_threshold = min(.65, threshold) if window_threshold is None else window_threshold
        if not 0 < self.window_threshold <= threshold:
            raise ValueError('分段声纹复核阈值无效')
        selected = profiles.current()
        if selected is None or selected.model != encoder.model_id or len(selected.reference) != encoder.dimension:
            raise ValueError('须先选择与本机声纹模型匹配的佩戴者档案')
        self.initial_selection = selected
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wearer-verify')

    def begin(self):
        try:
            return self.profiles.current()
        except (ValueError, OSError, sqlite3.Error):
            return None

    def submit(self, profile, pcm):
        abandoned = threading.Event()
        try:
            future = self.pool.submit(self._verify, profile, pcm, abandoned)
        except RuntimeError:
            # 会话结束时，正在收尾的 ASR 线程仍可能交回最后一段。
            future = Future()
            future.set_result(Verification(profile, 'unavailable', 0.0))
        return VoiceCheck(future, abandoned)

    def _verify(self, profile, pcm, abandoned):
        start = time.monotonic()
        def result(status):
            return Verification(profile, status, round((time.monotonic()-start)*1000,2))
        size = len(pcm)
        minimum = RATE * 2 * MIN_SPEECH_MS // 1000
        if profile is None or profile.model != self.encoder.model_id:
            return result('profile_unavailable')
        if size % 2 or size < minimum or size > RATE * 2 * 16:
            return result('insufficient_audio')
        try:
            if abandoned.is_set():
                return result('cancelled')
            if not self.profiles.still_current(profile):
                return result('selection_changed')
            vector = unit_vector(self.encoder.embed(pcm))
            if float(vector @ profile.reference) < self.threshold:
                return result('not_verified')
            # 全句先独立通过。短窗包含的音节较少，两端分别与同一份注册模板复核。
            # 清晰的换人可以否决整句，不要求两个不同音节彼此达到全句登记分数。
            if size >= 2 * minimum:
                width = max(RATE*2*12//10, min(RATE*2*2, size//4*2))
                for section in (pcm[:width], pcm[-width:]):
                    if abandoned.is_set():
                        return result('cancelled')
                    partial = unit_vector(self.encoder.embed(section))
                    if float(partial @ profile.reference) < self.window_threshold:
                        return result('not_verified')
            if not self.profiles.still_current(profile):
                return result('selection_changed')
            return result('verified')
        except (RuntimeError, ValueError, OSError, sqlite3.Error):
            return result('unavailable')

    def permits(self, result):
        try:
            return result.status == 'verified' and self.profiles.still_current(result.profile)
        except (ValueError, OSError, sqlite3.Error):
            return False

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def settings(path=None):
    try:
        value = json.loads(Path(SETTINGS if path is None else path).read_text('utf-8'))
    except FileNotFoundError:
        if (PROFILE_DIR / 'profiles.sqlite3').is_file() and Profiles(PROFILE_DIR).current() is not None:
            raise ValueError('已选佩戴者的核验配置缺失，请恢复配置后开始')
        return None
    if not isinstance(value, dict) or type(value.get('enabled')) is not bool:
        raise ValueError('佩戴者核验配置的 enabled 必须为布尔值')
    return value


def configured_gate():
    cfg = settings()
    if cfg is None or cfg.get('enabled') is False:
        return None
    model = Path(cfg['model'])
    if not model.is_absolute() or type(cfg.get('threshold')) not in (int, float):
        raise ValueError('请配置盒端声纹模型的绝对路径和已选验证阈值')
    return WearerGate(Profiles(PROFILE_DIR), LocalEncoder(model), cfg['threshold'],
                      window_threshold=cfg.get('window_threshold'))


def panel_state():
    cfg = settings()
    if cfg is None or not cfg['enabled']:
        return None
    store = Profiles(PROFILE_DIR)
    current = store.current()
    return dict(names=store.names(), selected=current.person if current else None)


def select_for_session(person):
    cfg = settings()
    if cfg is None or not cfg['enabled']:
        raise ValueError('盒端佩戴者核验尚未启用')
    Profiles(PROFILE_DIR).select(person)


def enroll_files(store, encoder, person, files, *, replace=False):
    if not 1 <= len(files) <= MAX_SAMPLES:
        raise ValueError('请选择一至五段本人同意登记的录音')
    vectors = []
    for path in files:
        with wave.open(str(path),'rb') as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth()) != (RATE,1,2):
                raise ValueError('登记音频须为单声道 16 kHz 16 位 PCM')
            if not RATE * MIN_SPEECH_MS // 1000 <= f.getnframes() <= RATE * 16:
                raise ValueError('登记音频时长须为 0.8 至 16 秒')
            pcm = f.readframes(f.getnframes())
            if len(pcm) != 2*f.getnframes():
                raise ValueError('登记音频不完整')
            vectors.append(encoder.embed(pcm))
    store.register(person, encoder.model_id, vectors, replace=replace)


def main():
    ap=argparse.ArgumentParser(description='在盒内登记、选择和查看佩戴者声纹档案')
    ap.add_argument('--profiles',type=Path,default=PROFILE_DIR)
    commands=ap.add_subparsers(dest='action',required=True)
    commands.add_parser('list')
    commands.add_parser('select').add_argument('person')
    add=commands.add_parser('enroll')
    add.add_argument('person')
    add.add_argument('wav',nargs='+',type=Path)
    add.add_argument('--model',type=Path)
    add.add_argument('--replace',action='store_true')
    args=ap.parse_args()
    store=Profiles(args.profiles)
    if args.action=='enroll':
        model=args.model or (settings() or {}).get('model')
        if not model:
            ap.error('请指定本地声纹模型')
        enroll_files(store, LocalEncoder(model), args.person, args.wav, replace=args.replace)
    elif args.action=='select':
        store.select(args.person)
    current=store.current()
    print(json.dumps(dict(profiles=store.names(), selected=current.person if current else None),ensure_ascii=False))


if __name__=='__main__':
    main()
