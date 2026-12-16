"""按原时钟核对恢复请求的最长播放窗口；只读原Z16回放结果。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import wave


def audit(frames, wav, summary):
    with wave.open(str(wav), 'rb') as sound:
        duration_ns = round(sound.getnframes() / sound.getframerate() * 1e9)
    rows = [json.loads(line) for line in frames.read_text(encoding='utf-8').splitlines() if line]
    windows = []
    for index, row in enumerate(rows):
        event = row.get('occlusionExit') or {}
        if not event.get('restored_semantic_request_only'):
            continue
        stop = next((later for later in rows[index + 1:]
                     if later['sourceEpoch'] != row['sourceEpoch']
                     or later['newState'] != 'candidate'
                     or not (later.get('occlusionExit') or {}).get('b_visible_gap_reappeared')),
                    None)
        stop_ns = (stop['evaluationNs'] if stop is not None
                   else rows[-1]['originalDeadlineNs'])
        budget_ns = max(0, stop_ns - row['evaluationNs'])
        windows.append({'seq': row['seq'], 'epoch': row['sourceEpoch'],
                         'stop_seq': stop['seq'] if stop else None,
                         'stop_state': stop['newState'] if stop else None,
                         'best_case_play_budget_s': round(budget_ns / 1e9, 6),
                         'zero_start_completion_possible': budget_ns >= duration_ns})
    box = [row for row in rows if 3200 <= row['seq'] <= 3800
           and row['sourceEpoch'] == 2]
    semantic = json.loads(summary.read_text(encoding='utf-8'))
    requested = {item['source_seq'] for item in semantic['semantic_requests_only']
                 if item['kind'] == 'semantic_request_only'
                 and item.get('phrase') == 'restored'}
    return {'schema': 'classroom-recovery-delivery-budget.v1',
            'evidence': 'original_Z16_recomputed_states_original_evaluation_clock_zero_start_latency',
            'frames': len(rows), 'wav_duration_s': duration_ns / 1e9,
            'eligible_windows': windows,
            'semantic_requests_without_player_ack': [item for item in windows
                                                     if item['seq'] in requested],
            'box_window_3200_3800': {'frames': len(box),
                'states': dict(Counter(row['newState'] for row in box)),
                'restored_requests': sum(bool((row.get('occlusionExit') or {}).get(
                    'restored_semantic_request_only')) for row in box)},
            'limits': '零起播延迟是完播上界；不含PipeWire回执或用户实听'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--wav', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.frames, args.wav, args.summary)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
