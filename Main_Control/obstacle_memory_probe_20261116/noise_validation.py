"""显式合成噪声与画外自移扫；真值独立于送给记忆核的测量。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from memory import ObstacleMemory


def pose(x=0., z=0., yaw_deg=0.):
    angle = np.deg2rad(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    result[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    result[0, 3], result[2, 3] = x, z
    return result


def frame(sequence, t, transform, point=None, **changes):
    values = dict(session_id='synthetic-noise', source_epoch=1,
        reference_epoch=1, clock_id='synthetic-sdk-seconds',
        calibration_id='synthetic-fixed-calibration', object_id='target',
        frame_id=f'f{sequence}', sequence=sequence, observed_s=t,
        pose_observed_s=t, pose_valid_until_s=t+.2, now_s=t+.01,
        T_anchor_camera=transform, point_in_camera_m=point,
        point_uncertainty_m=.05, pose_uncertainty_m=.05)
    values.update(changes)
    return values


def run(seed=20261116, repetitions=100):
    rng = np.random.default_rng(seed)
    anchor_truth = np.array([0., 0., 2.5])
    rows = []
    for age in (.5, 1., 1.5, 2.):
        for travel in (0., .1, .3, .6):
            for yaw in (0., 45., 90.):
                true_current = pose(travel, 0., yaw)
                truth_camera = true_current[:3, :3].T @ (
                    anchor_truth-true_current[:3, 3])
                for trial in range(repetitions):
                    memory = ObstacleMemory()
                    # 仅为受控假设：首帧点噪声3cm，首姿态平移2cm/转角1°。
                    first_point = anchor_truth+rng.normal(0., .03, 3)
                    first_pose = pose(rng.normal(0., .02), rng.normal(0., .02),
                                      rng.normal(0., 1.))
                    memory.update(**frame(1, 0., first_pose, first_point))
                    # 隐藏期姿态噪声随年龄增大；数值不来自D435i实测。
                    current_pose = pose(
                        travel+rng.normal(0., .02+.025*age),
                        rng.normal(0., .02+.025*age),
                        yaw+rng.normal(0., 1.5+age))
                    result = memory.update(**frame(2, age, current_pose))
                    estimate = result['camera_relative_m']
                    error = (float(np.linalg.norm(np.asarray(estimate)-truth_camera))
                             if estimate is not None else None)
                    rows.append(dict(age_s=age, travel_m=travel, head_yaw_deg=yaw,
                        trial=trial, state=result['state'], reason=result['reason'],
                        truth_x_m=float(truth_camera[0]),
                        truth_y_m=float(truth_camera[1]),
                        truth_z_m=float(truth_camera[2]),
                        estimated_x_m=estimate[0] if estimate else None,
                        estimated_y_m=estimate[1] if estimate else None,
                        estimated_z_m=estimate[2] if estimate else None,
                        error_m=error, stop_suggested=result['stop_suggested'],
                        body_relative_is_null=result['body_relative_m'] is None))
    groups = []
    for age in (.5, 1., 1.5, 2.):
        for travel in (0., .1, .3, .6):
            for yaw in (0., 45., 90.):
                chosen = [r for r in rows if r['age_s'] == age and
                          r['travel_m'] == travel and r['head_yaw_deg'] == yaw]
                errors = [r['error_m'] for r in chosen if r['error_m'] is not None]
                groups.append(dict(age_s=age, travel_m=travel, head_yaw_deg=yaw,
                    trials=len(chosen), estimated_count=len(errors),
                    unknown_count=sum(r['state'] == 'unknown' for r in chosen),
                    drop_rate=sum(r['state'] == 'unknown' for r in chosen)/len(chosen),
                    error_mean_m=float(np.mean(errors)) if errors else None,
                    error_p95_m=float(np.quantile(errors, .95)) if errors else None,
                    error_max_m=max(errors) if errors else None))
    # 同一无噪声真值：画外物体自己横移0.5m，算法没有反证时无法发现。
    memory = ObstacleMemory()
    memory.update(**frame(1, 0., pose(), anchor_truth))
    hidden = memory.update(**frame(2, .5, pose()))
    moved_truth = anchor_truth+np.array([.5, 0., 0.])
    hidden_error = float(np.linalg.norm(np.asarray(hidden['camera_relative_m'])-
                                       moved_truth))
    contradicted = memory.update(**frame(3, .6, pose(),
                                        motion_contradiction=True))
    summary = dict(schema='obstacle-memory-noise-sweep.v1', seed=seed,
        repetitions_per_condition=repetitions, rows=len(rows), groups=groups,
        hidden_target_move=dict(move_m=.5, without_contradiction_state=hidden['state'],
            without_contradiction_reason=hidden['reason'],
            actual_error_m=hidden_error,
            with_contradiction_state=contradicted['state'],
            with_contradiction_reason=contradicted['reason']),
        assumptions=dict(point_noise_std_m=.03, initial_translation_std_m=.02,
            initial_yaw_std_deg=1., current_translation_std_m='0.02+0.025*age_s',
            current_yaw_std_deg='1.5+age_s',
            noise_source='synthetic_development_choice_not_hardware_measurement',
            threshold_source='memory_defaults_development_choice',
            truth='independent_exact_pose_and_target_point',
            dropped_estimate_error='null_not_zero'),
        limitation='画外物体无反证地移动时仍按静止估计；手机RGB没有米制深度或实测位姿')
    return rows, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=100)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error('输出目录已存在，请指定新目录，保留已有结果')
    if args.repetitions < 1:
        parser.error('repetitions必须为正整数')
    rows, summary = run(repetitions=args.repetitions)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (args.out_dir/'noise_trajectory.csv').open('w', newline='',
             encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir/'noise_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(rows=len(rows), hidden_target_move=summary['hidden_target_move'],
                          first_group=summary['groups'][0]), ensure_ascii=False))
