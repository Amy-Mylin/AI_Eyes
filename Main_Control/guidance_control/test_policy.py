"""局部提示政策的正反场景；全部为明确合成依据，不代表现场许可。"""

import copy
import unittest

from control import GuidanceControl
from policy import GuidancePolicy


def fact(seq=1, *, obstacle='chair-a', side='right', now=1000):
    frame = f'f{seq}'
    expiry_s = (now + 400) / 1000
    part = {'status': '已观测', 'covered_cells': 4,
            'earliest_expiry_s': expiry_s, 'missing': []}
    certified = {'status': 'certified_observed',
        'width_margin_m': .20 if side == 'right' else .12,
        'segments': {name: copy.deepcopy(part) for name in
                     ('approach','alongside','turn','exit')},
        'certificate': {'swept_cells': [{'row': 1, 'col': 2}],
                        'source_frame_ids': [frame],
                        'earliest_expiry_s': expiry_s,
                        'turn_envelope': 'axis_aligned_square_enclosing_body_circumcircle'},
        'missing': []}
    certified['certificate']['swept_cells'][0].update(
        floor_source_frame_id=frame, dynamic_source_frame_id=frame,
        expires_at_s=expiry_s)
    unknown = {'status': 'unknown', 'segments': {}, 'certificate': None,
               'missing': [{'segment': 'exit', 'reason': 'unobserved_cells'}]}
    return {'schema': 'guidance-policy.v1', 'session_id': 'walk-one',
        'task_id': 'task-one',
        'source_epoch': 1, 'pose_reference_epoch': 1,
        'source_frame_id': frame, 'sequence': seq,
        'clock_id': 'clock-one', 'boot_id': 'boot-one',
        'sdk_clock_domain': 'timestamp_domain.global_time',
        'deadline_clock_domain': 'host_monotonic_same_boot',
        'source_ref': f'walk-one:epoch1:{seq}',
        'observed_mono_ms': now, 'valid_until_mono_ms': now + 400,
        'forward_blocked': True,
        'bypass': {'schema': 'local-bypass-evidence.v1',
            'session_id': 'walk-one', 'source_epoch': 1, 'sequence': seq,
            'source_frame_id': frame, 'boot_id': 'boot-one',
            'sdk_clock_domain': 'timestamp_domain.global_time',
            'deadline_clock_domain': 'host_monotonic_same_boot',
            'observed_at_monotonic_s': now / 1000,
            'source_valid_until_monotonic_s': expiry_s,
            'valid_until_monotonic_s': expiry_s,
            'reference_epoch': 1, 'coordinate_frame': 'task_ground_x_left_z_forward',
            'evidence_type': 'synthetic_fixture', 'obstacle_id': obstacle,
            'envelope': {'body_radius_m': .34475,
                'camera_foot_to_body_center_bound_m': .04,
                'geometry_error_bound_m': .03, 'effective_radius_m': .41475,
                'offset_bound_source': 'measured-fixture', 'valid_scope': 'same-rig'},
            'body': {'profile_source': 'measured-body-fixture'},
            'task_forward_source': 'confirmed-task-axis',
            'ground_source': 'observed-ground',
            'left': certified if side == 'left' else unknown,
            'right': certified if side == 'right' else unknown,
            'movement_permission': False},
        'authorization': {'approved': True, 'movement_permission': True,
            'obstacle_id': obstacle, 'side': side, 'source_frame_id': frame,
            'valid_until_mono_ms': now + 400},
        'motion': {'state': 'moving', 'head_turn_only': False,
                   'approaching_unknown': False,
                   'source_ref': f'walk-one:epoch1:{seq}',
                   'position_source_ref': f'pose-{seq}',
                   'pose_epoch': 1, 'body_center_z_m': .5 + seq * .2,
                   'valid_until_mono_ms': now + 400}}


class GuidancePolicyTest(unittest.TestCase):
    def test_both_certified_sides_choose_wider_once_then_keep_selected_side(self):
        policy = GuidancePolicy()
        first = fact(seq=1, now=1000)
        first['bypass']['left'] = copy.deepcopy(first['bypass']['right'])
        first['bypass']['left']['width_margin_m'] = .32
        first['bypass']['right']['width_margin_m'] = .12
        first['authorization']['sides'] = ['left', 'right']
        chosen = policy.observe(first, 1000, fixture=True)
        self.assertEqual(chosen['kind'], 'advice')
        self.assertIn('左侧', chosen['text'])
        second = fact(seq=2, now=1100)
        second['bypass']['right'] = copy.deepcopy(first['bypass']['right'])
        second['bypass']['left'] = copy.deepcopy(first['bypass']['left'])
        for side in ('left', 'right'):
            second['bypass'][side]['certificate']['source_frame_ids'] = ['f2']
            second['bypass'][side]['certificate']['earliest_expiry_s'] = 1.5
            for cell in second['bypass'][side]['certificate']['swept_cells']:
                cell['expires_at_s'] = 1.5
            for segment in second['bypass'][side]['segments'].values():
                segment['earliest_expiry_s'] = 1.5
        second['bypass']['left']['width_margin_m'] = .05
        second['bypass']['right']['width_margin_m'] = .4
        second['authorization']['sides'] = ['left', 'right']
        kept = policy.observe(second, 1100, fixture=True)
        self.assertIn('左侧', kept['text'])

    def test_fractional_observed_ns_keeps_original_five_hundred_ms_without_501(self):
        current = fact(now=1000)
        bypass = current['bypass']
        bypass['observed_at_monotonic_s'] = 1.000658847
        bypass['source_valid_until_monotonic_s'] = 1.500658847
        bypass['valid_until_monotonic_s'] = 1.400658847
        self.assertEqual(GuidancePolicy().observe(current, 1100, fixture=True)['kind'],
                         'advice')
        too_long = copy.deepcopy(current)
        too_long['bypass']['source_valid_until_monotonic_s'] += .000001
        self.assertEqual(GuidancePolicy().observe(too_long, 1100, fixture=True)['kind'],
                         'silent')
        wrong_millisecond = copy.deepcopy(current)
        wrong_millisecond['bypass']['observed_at_monotonic_s'] += .001
        self.assertEqual(GuidancePolicy().observe(wrong_millisecond, 1100,
                                                  fixture=True)['kind'], 'silent')

    def test_controlled_static_cells_require_current_scene_fact(self):
        current = fact(seq=1, now=1000)
        current['bypass']['right']['certificate'][
            'conditional_on_controlled_static_scene'] = True
        cell = current['bypass']['right']['certificate']['swept_cells'][0]
        cell.update(support_kind='controlled_static_free_memory',
            dynamic_source_frame_id=None, static_free_source_frame_id='old-raw',
            static_free_capture_pose_frame_id='old-pose',
            static_free_original_dynamic_deadline_s=.9,
            static_free_expires_at_s=1.4)
        current['bypass']['controlled_static_free'] = {
            'scene_id': 'scene-a', 'scene_source': '本测试场务',
            'scene_valid_until_s': 1.4}
        self.assertEqual(GuidancePolicy().observe(current, 1000,
            fixture=True)['kind'], 'silent')
        current['scene_control'] = {'status': 'verified',
            'schema': 'controlled-single-chair.v1',
            'id': 'scene-a', 'source': '本测试场务',
            'session_id': 'walk-one', 'source_epoch': 1,
            'boot_id': 'boot-one', 'no_other_movers_verified': True,
            'chair_stationary_verified': True, 'valid_until_s': 1.4}
        self.assertEqual(GuidancePolicy().observe(current, 1000,
            fixture=True)['kind'], 'advice')

    def test_floor_pending_setup_is_one_semantic_information_message(self):
        policy = GuidancePolicy()
        first = fact(seq=1, now=1000)
        first['setup'] = {'status': 'floor_pending'}
        second = fact(seq=2, now=1060)
        second['setup'] = {'status': 'floor_pending'}
        a = policy.observe(first, 1000, fixture=True)
        b = policy.observe(second, 1060, fixture=True)
        self.assertEqual(a['kind'], 'setup')
        self.assertEqual(a['priority'], 'information')
        self.assertEqual(a['key'], b['key'])
        self.assertEqual(a['text'], '请先站定，稍微低头，我确认一下脚前。')
        another = GuidancePolicy()
        resumed = fact(seq=1, now=1000)
        resumed['source_epoch'] = 2
        resumed['setup'] = {'status': 'relocalization_pending'}
        guidance = another.observe(resumed, 1000, fixture=True)
        self.assertEqual(guidance['text'], '请先停步，我还没确认你的位置。')

    def test_resumed_source_epoch_keeps_independent_pose_reference_epoch(self):
        current = fact(seq=1, now=1000)
        current['source_epoch'] = current['bypass']['source_epoch'] = 2
        current['source_ref'] = current['motion']['source_ref'] = 'walk-one:epoch2:1'
        current['bypass']['evidence_type'] = 'saved_or_live_depth'
        policy = GuidancePolicy()
        self.assertEqual(policy.observe(current, 1000, fixture=False)['kind'], 'advice')
        current['pose_reference_epoch'] = 2
        policy = GuidancePolicy()
        self.assertEqual(policy.observe(current, 1000, fixture=False)['kind'], 'silent')

    def test_certified_side_once_refresh_same_key_and_other_chair_new(self):
        policy = GuidancePolicy()
        first = policy.observe(fact(), 1000, fixture=True)
        second = policy.observe(fact(2, now=1060), 1060, fixture=True)
        third = policy.observe(fact(3, obstacle='chair-b', now=1120), 1120, fixture=True)
        self.assertEqual(first['text'], '前方有障碍，建议从右侧绕。')
        self.assertEqual(first['key'], second['key'])
        self.assertNotEqual(first['key'], third['key'])

    def test_unknown_far_silent_near_boundary_stop_then_one_safe_look(self):
        policy = GuidancePolicy()
        a = fact()
        a['authorization']['approved'] = False
        self.assertEqual(policy.observe(a, 1000, fixture=True)['kind'], 'silent')
        b = fact(2, now=1060)
        b['authorization']['approved'] = False
        b['motion'].update(approaching_unknown=True,
                           distance_to_unknown_m=.4, stop_budget_m=.5)
        self.assertEqual(policy.observe(b, 1060, fixture=True)['kind'], 'safety_stop')
        c = fact(3, now=1120)
        c['authorization']['approved'] = False
        c['motion']['state'] = 'standing'
        c['look_action'] = {'action': 'look_down', 'safe_from_here': True,
                            'missing_segment': 'approach',
                            'source_ref': c['source_ref'],
                            'valid_until_mono_ms': 1520}
        self.assertEqual(policy.observe(c, 1120, fixture=True)['text'],
                         '请稍微低头，我确认一下脚前的地面。')
        d = fact(4, now=1180)
        d['authorization']['approved'] = False
        d['motion']['state'] = 'standing'
        d['look_action'] = {**c['look_action'], 'source_ref': d['source_ref']}
        self.assertEqual(policy.observe(d, 1180, fixture=True)['text'],
                         '请稍微低头，我确认一下脚前的地面。')

    def test_same_unknown_risk_does_not_start_second_stop_episode(self):
        policy = GuidancePolicy()
        first = fact()
        first['authorization']['approved'] = False
        first['motion'].update(approaching_unknown=True,
                               distance_to_unknown_m=.2, stop_budget_m=.5)
        self.assertEqual(policy.observe(first, 1000, fixture=True)['kind'], 'safety_stop')
        repeat = fact(2, now=1060)
        repeat['authorization']['approved'] = False
        repeat['motion'].update(approaching_unknown=True,
                                distance_to_unknown_m=.2, stop_budget_m=.5)
        self.assertEqual(policy.observe(repeat, 1060, fixture=True)['kind'], 'silent')
        self.assertTrue(policy.stopped_by_device)

    def test_independent_completed_stop_can_unlock_safe_standing_look(self):
        policy = GuidancePolicy()
        before = fact()
        before['authorization']['approved'] = False
        self.assertEqual(policy.observe(before, 1000, fixture=True)['kind'], 'silent')
        current = fact(2, obstacle=None, now=1060)
        current['authorization']['approved'] = False
        current['motion']['state'] = 'standing'
        current['stop_episode'] = {'schema': 'independent-stop-episode.v1',
            'source_kind': 'accepted_output_completed', 'session_id': current['session_id'],
            'source_epoch': current['source_epoch'], 'risk_id': 'front-risk',
            'accepted_mono_ms': 1040, 'valid_until_mono_ms': 2000}
        current['look_action'] = {'action': 'look_down', 'safe_from_here': True,
            'missing_segment': 'approach', 'source_ref': current['source_ref'],
            'valid_until_mono_ms': current['valid_until_mono_ms']}
        self.assertEqual(policy.observe(current, 1060, fixture=True)['kind'], 'look')
        invalid = fact(3, obstacle=None, now=1120)
        invalid['authorization']['approved'] = False
        invalid['motion']['state'] = 'standing'
        invalid['stop_episode'] = {**current['stop_episode'], 'source_epoch': 0}
        invalid['look_action'] = {**current['look_action'],
            'source_ref': invalid['source_ref']}
        policy = GuidancePolicy()
        self.assertEqual(policy.observe(invalid, 1120, fixture=True)['kind'], 'silent')

    def test_imminent_collision_preempts_without_side_permission(self):
        policy = GuidancePolicy()
        a = fact()
        a['authorization']['approved'] = False
        a['hazard'] = {'kind': 'imminent_collision', 'risk_id': 'hazard-1',
                       'source_ref': a['source_ref'], 'valid_until_mono_ms': 1400}
        result = policy.observe(a, 1000, fixture=True)
        self.assertEqual((result['kind'], result['priority'], result['text']),
                         ('hard_stop', 'emergency', '停下。'))

    def test_no_envelope_or_permission_never_issues_side_advice(self):
        for change in ({'authorization': {'approved': False}},
                       {'bypass': {**fact()['bypass'], 'envelope': {}}}):
            with self.subTest(change=change):
                policy = GuidancePolicy()
                self.assertEqual(policy.observe(fact() | change, 1000,
                                                fixture=True)['kind'], 'silent')

    def test_same_side_survives_head_turn_and_new_chair_rearms(self):
        policy = GuidancePolicy()
        first = fact()
        first['bypass']['left'] = copy.deepcopy(first['bypass']['right'])
        first['bypass']['left']['width_margin_m'] = .10
        first['authorization']['sides'] = ['left','right']
        self.assertEqual(policy.observe(first, 1000, fixture=True)['key'],
                         'advice:chair-a:right')
        second = fact(2, now=1060)
        second['bypass']['left'] = copy.deepcopy(second['bypass']['right'])
        second['bypass']['left']['width_margin_m'] = .40
        second['authorization']['sides'] = ['left','right']
        second['motion']['head_turn_only'] = True
        second['forward_blocked'] = False
        second['bypass']['right']['segments']['approach'] = {
            'status': 'passed_not_current', 'covered_cells': 0,
            'earliest_expiry_s': None}
        second['bypass']['right']['certificate'].update(
            remaining_only=True, progress_along_locked_path_m=.4)
        self.assertEqual(policy.observe(second, 1060, fixture=True)['key'],
                         'advice:chair-a:right')
        third = fact(3, obstacle='chair-b', now=1120)
        self.assertEqual(policy.observe(third, 1120, fixture=True)['key'],
                         'advice:chair-b:right')

    def test_completion_requires_body_rear_and_current_connection(self):
        policy = GuidancePolicy()
        policy.observe(fact(), 1000, fixture=True)
        missing = fact(2, now=1060)
        missing['completion'] = {'obstacle_id': 'chair-a', 'side': 'right',
                                 'body_center_z_m': 1.6, 'obstacle_rear_z_m': 1.0}
        self.assertEqual(policy.observe(missing, 1060, fixture=True)['kind'], 'advice')
        complete = fact(3, now=1120)
        complete['scene_control'] = {'status': 'verified', 'id': 'scene-one',
            'session_id': 'walk-one', 'source_epoch': 1, 'boot_id': 'boot-one',
            'valid_until_s': 2.0}
        complete['motion']['body_center_z_m'] = 1.6
        complete['completion'] = {'obstacle_id': 'chair-a', 'side': 'right',
            'scene_id': 'scene-one', 'body_center_z_m': 1.6,
            'body_center_z_kind': 'camera_foot_minus_verified_center_bound',
            'body_radius_m': .34475, 'obstacle_rear_z_m': 1.0,
            'obstacle_relation': {'obstacle_id': 'chair-a', 'reference_epoch': 1,
                'source_frame_id': 'f3', 'rear_z_m': 1.0,
                'rear_source_frame_ids': ['f1', 'f2'], 'rear_valid_until_s': 1.52},
            'progress_certificate': {'task_id': 'task-one', 'obstacle_id': 'chair-a',
                'pose_epoch': 1, 'start_position_source_ref': 'pose-1',
                'current_position_source_ref': 'pose-3',
                'samples': [{'source_ref': 'pose-1', 'body_center_z_m': .7,
                             'observed_mono_ms': 1000},
                            {'source_ref': 'pose-3', 'body_center_z_m': 1.6,
                             'observed_mono_ms': 1120}]},
            'valid_until_mono_ms': 1520,
            'connected_passage_certificate': {'status': 'certified_observed',
                'current_revalidation': {'source_frame_id': 'f3',
                    'raw_depth_sha256': 'real-synthetic-z16-sha',
                    'sampled_original_ray_hits_on_old_cells': 1,
                    'no_new_static_free': True},
                'source_frame_ids': ['f3'], 'swept_cells': [{'row':1,'col':2,
                    'floor_source_frame_id':'f3','dynamic_source_frame_id':'f3',
                    'expires_at_s':1.52}],
                'earliest_expiry_s': 1.52, 'missing': []}}
        self.assertEqual(policy.observe(complete, 1120, fixture=True)['text'],
                         '已绕过，可以继续向前。')
        for label in ('old_pose', 'wrong_obstacle', 'fake_cells', 'no_real_progress'):
            with self.subTest(label=label):
                rejected = copy.deepcopy(complete)
                if label == 'old_pose':
                    rejected['completion']['progress_certificate']['pose_epoch'] = 0
                elif label == 'wrong_obstacle':
                    rejected['completion']['obstacle_relation']['obstacle_id'] = 'other'
                elif label == 'fake_cells':
                    rejected['completion']['connected_passage_certificate']['swept_cells'] = [{}]
                else:
                    rejected['completion']['progress_certificate']['samples'][0][
                        'body_center_z_m'] = 1.59
                another = GuidancePolicy()
                another.observe(fact(), 1000, fixture=True)
                self.assertNotEqual(another.observe(rejected, 1120,
                                                     fixture=True)['kind'], 'completed')
        later = fact(4, now=1180)
        self.assertEqual(policy.observe(later, 1180, fixture=True)['kind'], 'silent')

    def test_head_turn_without_body_approach_is_not_stop_and_old_epoch_rejected(self):
        policy = GuidancePolicy()
        first = fact()
        first['authorization']['approved'] = False
        first['motion'].update(approaching_unknown=True,
                               distance_to_unknown_m=.2, stop_budget_m=.5,
                               head_turn_only=True)
        self.assertEqual(policy.observe(first, 1000, fixture=True)['kind'], 'silent')
        later = fact(2, now=1060)
        later['source_epoch'] = 2
        later['bypass']['source_epoch'] = 2
        later['bypass']['reference_epoch'] = 2
        policy.observe(later, 1060, fixture=True)
        old = fact(3, now=1120)
        with self.assertRaises(ValueError):
            policy.observe(old, 1120, fixture=True)

    def test_controller_navigation_refresh_withdraw_and_pause_silence(self):
        control = GuidanceControl(instance_id='policy-main', fixture_mode=True)
        for role, instance, data in (
            ('test_fixture','source-one',{'scene_state':True,'guidance_refresh':True}),
            ('interaction','output-one',{'playback':True,'guidance_refresh':True})):
            control.handle({'schema_version':'interaction.v0.1','type':'capabilities.result',
                'status':'ok','timestamp_mono_ms':1000,'clock_id':'clock-one',
                'evidence_mode':'synthetic',
                'producer':{'role':role,'instance_id':instance},'data':data})
        control.mode='active_local'  # 仅隔离政策合同，不模拟真人开始。
        control.task_kind='local'
        control.task_id='fixture-task'
        def send(value, when):
            return control.handle({'schema_version':'interaction.v0.1',
                'type':'guidance.policy_evidence','timestamp_mono_ms':when,
                'clock_id':'clock-one','evidence_mode':'synthetic',
                'producer':{'role':'test_fixture','instance_id':'source-one'},
                'data':{'fact':value}})
        first = next(x for x in send(fact(),1000) if x['type']=='guidance.event')
        update = next(x for x in send(fact(2,now=1060),1060) if x['type']=='guidance.event')
        self.assertEqual(first['data']['event_id'],update['data']['event_id'])
        self.assertTrue(update['data']['refresh'])
        missing = fact(3,now=1120)
        missing['authorization']['approved']=False
        out = send(missing,1120)
        self.assertTrue(any(x['type']=='output.cancel' for x in out))
        self.assertFalse(any(x['type']=='guidance.event' for x in out))
        self.assertFalse(any(x['type']=='guidance.event' for x in
            send(fact(4,now=1600),1600)))  # 旧方向取消未获设备回执，不能叠新句。
        control.mode='paused'
        self.assertFalse(any(x['type']=='guidance.event' for x in
            send(fact(5,now=1660),1660)))

    def test_controller_look_holds_same_event_and_completed_advice_stays_quiet(self):
        control = GuidanceControl(instance_id='policy-main', fixture_mode=True)
        for role, instance, data in (
            ('test_fixture','source-one',{'scene_state':True,'guidance_refresh':True}),
            ('interaction','output-one',{'playback':True,'guidance_refresh':True,
                                         'guidance_single_segment':True})):
            control.handle({'schema_version':'interaction.v0.1','type':'capabilities.result',
                'status':'ok','timestamp_mono_ms':1000,'clock_id':'clock-one',
                'evidence_mode':'synthetic',
                'producer':{'role':role,'instance_id':instance},'data':data})
        control.mode='active_local'
        control.task_kind='local'
        control.task_id='fixture-task'
        def send(value, when):
            return control.handle({'schema_version':'interaction.v0.1',
                'type':'guidance.policy_evidence','timestamp_mono_ms':when,
                'clock_id':'clock-one','evidence_mode':'synthetic',
                'producer':{'role':'test_fixture','instance_id':'source-one'},
                'data':{'fact':value}})
        first = next(x for x in send(fact(),1000) if x['type']=='guidance.event')
        control.handle({'schema_version':'interaction.v0.1','type':'playback.status',
            'timestamp_mono_ms':1100,'clock_id':'clock-one','evidence_mode':'synthetic',
            'producer':{'role':'interaction','instance_id':'output-one'},
            'data':{'source_event_id':first['data']['event_id'],'utterance_id':'u1',
                'segment_index':0,'priority':'navigation','state':'completed',
                'occurred_mono_ms':1100}})
        control.handle({'type':'guidance.tick','timestamp_mono_ms':1401})
        same = send(fact(2,now=1450),1450)
        self.assertFalse(any(x['type']=='guidance.event' for x in same))
        other = send(fact(3,obstacle='chair-b',now=1510),1510)
        self.assertEqual(len([x for x in other if x['type']=='guidance.event']),1)

        control.policy.reset(); control.policy_completed_keys.clear()
        control.current_event_id=None
        base = fact(4,now=1570)
        base['authorization']['approved']=False
        base['motion'].update(approaching_unknown=True,
                              distance_to_unknown_m=.2,stop_budget_m=.5)
        send(base,1570)
        look = fact(5,now=1630)
        look['authorization']['approved']=False
        look['motion']['state']='standing'
        look['look_action']={'action':'look_down','safe_from_here':True,
            'missing_segment':'approach','source_ref':look['source_ref'],
            'valid_until_mono_ms':2030}
        first_look=next(x for x in send(look,1630) if x['type']=='guidance.event')
        repeated=fact(6,now=1700)
        repeated['authorization']['approved']=False
        repeated['motion']['state']='standing'
        repeated['look_action']={**look['look_action'],
            'source_ref':repeated['source_ref'],'valid_until_mono_ms':2100}
        out=send(repeated,1700)
        self.assertFalse(any(x['type']=='output.cancel' for x in out))
        update=next(x for x in out if x['type']=='guidance.event')
        self.assertEqual(update['data']['event_id'],first_look['data']['event_id'])
        self.assertTrue(update['data']['refresh'])


if __name__=='__main__':
    unittest.main()
