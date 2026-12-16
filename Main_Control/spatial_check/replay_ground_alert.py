"""用同一会话连续原始彩深复算近地提醒；播放器仅作定时模拟。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from threading import RLock
from unittest.mock import patch
import wave

import cv2

import recovery_runtime
from near_ground import TRIAL_PROFILE
from recovery_runtime import RecoveryRuntime
from replay_ground_recovery import ForbiddenDevice, UnsupportedRetry


class TimedPlayer:
    def __init__(self, durations):
        self.lock=RLock()
        self.active_key=self.pending=self.resolving=None
        self.active=None
        self.attempted=set()
        self.events=[]
        self.now=0
        self.durations=durations
        self.callback=lambda row: None

    def _emit(self, state, item):
        row=dict(state=state,phrase=item['phrase'],sourceEpoch=item['epoch'],
                 sourceSeq=item['seq'],boxNs=self.now)
        self.events.append(row)
        self.callback(row)

    def advance(self, now):
        self.now=now
        item=self.active
        if item is None:
            return
        if not item['started'] and now>=item['startNs']:
            item['started']=True
            self._emit('started',item)
        finish=item['startNs']+self.durations[item['phrase']]
        if now>=finish and finish<=item['deadline'] and item['started']:
            self._emit('completed',item)
            self.active=self.active_key=None
        elif now>=item['deadline']:
            self.cancel('原观察到期')

    def request(self, phrase, epoch, seq, deadline):
        key=(phrase,epoch)
        if self.active and (self.active['phrase'],self.active['epoch'])==key:
            self.active['deadline']=deadline
            self.active['seq']=seq
            self.active_key=(phrase,epoch,seq,deadline,0)
            return
        if key in self.attempted:
            return
        if self.active:
            self.cancel('状态切换')
        self.attempted.add(key)
        self.active=dict(phrase=phrase,epoch=epoch,seq=seq,deadline=deadline,
                         requestNs=self.now,startNs=self.now+59_000_000,started=False)
        self.active_key=(phrase,epoch,seq,deadline,0)
        self._emit('requested',self.active)

    def cancel(self, reason, **kwargs):
        if self.active:
            if self.active['started']:
                self._emit('cancelled',self.active)
            self.active=self.active_key=None

    def rearm(self, phrase, epoch):
        self.attempted.discard((phrase,epoch))
        return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--session-dir',type=Path,required=True)
    parser.add_argument('--first',type=int,required=True)
    parser.add_argument('--last',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--assets-dir',type=Path,required=True)
    args=parser.parse_args()
    source=None
    frames={}
    with (args.session_dir/'events.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            if row.get('kind')=='source':
                source=row
            elif row.get('kind')=='observation' and args.first<=row.get('seq',-1)<=args.last:
                frames[row['seq']]=row
    if not source or len(frames)!=args.last-args.first+1:
        raise ValueError('原连续帧或来源元数据缺失')
    durations={}
    for wav in args.assets_dir.glob('*.wav'):
        with wave.open(str(wav),'rb') as handle:
            durations[wav.stem]=round(handle.getnframes()/handle.getframerate()*1e9)
    player=TimedPlayer(durations)
    runtime=RecoveryRuntime(sensor=ForbiddenDevice(),rs=ForbiddenDevice(),
        intrinsics=source['depthIntrinsics'],scale=source['depthScaleM'],
        session=source['session'],epoch=source['sourceEpoch'],record=lambda row: None,
        player=player,ground_profile=dict(TRIAL_PROFILE))
    player.callback=runtime.audio_event
    rows=[]
    with patch.object(recovery_runtime,'AutoReobserveSession',UnsupportedRetry):
        for seq in range(args.first,args.last+1):
            old=frames[seq]
            observed,now=old['observedNs'],old['emittedNs']
            player.advance(now)
            raw=cv2.imread(str(args.session_dir/f'{seq:06d}.png'),cv2.IMREAD_UNCHANGED)
            color=cv2.imread(str(args.session_dir/f'{seq:06d}.jpg'),cv2.IMREAD_COLOR)
            if raw is None or color is None:
                raise ValueError(f'原始图像缺失 {seq}')
            old_gap=old.get('gapEvidence')
            old_near=old_gap and old_gap.get('reason')=='near_ground'
            prior=dict(state='unknown' if old_near else old['state'],
                       candidate=None if old_near else old.get('candidate'),
                       gap_evidence=None if old_near else old_gap,
                       text='当前空间未确认' if old_near else old['text'])
            with patch.object(recovery_runtime.time,'monotonic_ns',return_value=now):
                result=runtime.observe(raw,color,prior,seq=seq,observed_ns=observed,
                    sdk_frame=old['original']['depthFrame'])
            ground=result['nearGround']
            if not result['stopRequired'] or result['footSpaceConfirmed'] or ground['movementPermission']:
                raise AssertionError(f'错误通行许可 {seq}')
            rows.append(dict(seq=seq,observedNs=observed,emittedNs=now,
                oldGround=(old.get('observationRecovery') or {}).get('nearGround',{}).get('status'),
                nearGround=ground['status'],candidateGround=ground['candidateStatus'],
                obstacleReturns=(ground.get('obstacle') or {}).get('returns'),
                blockedCells=(ground.get('coverage') or {}).get('blockedCells'),
                moving=result['viewStability']['moving'],cueKind=result['cueKind'],
                state=result['recoveryState'],stopRequired=result['stopRequired']))
    runtime.close()
    counts=Counter((x['phrase'],x['state']) for x in player.events)
    result=dict(schema='ground-alert-offline-replay.v1',session=source['session'],
        range=[args.first,args.last],audioMode='timed fake player; 59ms assumed startup; actual WAV header duration',
        wavDurationNs=durations,
        counts={f'{k[0]}:{k[1]}':v for k,v in counts.items()},
        firstBlocked=next((row for row in rows if row['nearGround']=='blocked'),None),
        events=player.events,rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','events')},ensure_ascii=False))


if __name__=='__main__':
    main()
