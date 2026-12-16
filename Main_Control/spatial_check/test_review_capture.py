"""合成capture格式验证离线逐段入口；不导入或开启设备SDK。"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from review_capture import run
from test_check import scene, settings


class ReviewCaptureTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.base = Path(self.folder.name)
        synthetic = settings('depth.png')
        self.intr = synthetic['intrinsics']
        self.scope = synthetic['scope']
        self.scope.update(measurement_height_m=1.6,
                          measurement_height_source='合成几何观察高度')
        self.body = synthetic['body']
        self.body.update(width_m=None, height_m=None, depth_m=None, clearance_m=None,
                         source='待实测', width_source='待实测', height_source='待实测',
                         depth_source='待实测', clearance_source='待商定')
        self.roi_file = self.base / 'roi.json'
        self.scope_file = self.base / 'scope.json'
        self.roi_file.write_text(json.dumps({'x0':80,'y0':270,'x1':560,'y1':470,
                                             'source':'合成地面区域'},ensure_ascii=False),encoding='utf-8')
        self.scope_file.write_text(json.dumps(self.scope,ensure_ascii=False),encoding='utf-8')
        self.manifest = {'schema':'spatial-capture.v1','evidence_type':'synthetic_first_hit_z16',
                         'session_id':'synthetic-review','boot_id':'synthetic-boot',
                         'depth':{'intrinsics':self.intr,'scale_m':0.001},
                         'setup':{'camera_mount':{'height_m':1.0,'source':'合成尺量'},
                                  'body':self.body},'stages':[]}
        self.add_stage('空地', scene(()), 1)
        self.add_stage('宽', scene([(-.42,-.35,1.8,2.15,1.7),
                                  (.35,.42,1.8,2.15,1.7)]), 2)
        self.manifest_file = self.base / 'manifest.json'

    def tearDown(self):
        self.folder.cleanup()

    def add_stage(self, label, pixels, number):
        index = len(self.manifest['stages'])
        folder = self.base / f'{index:02d}_{label}'
        folder.mkdir()
        Image.fromarray(pixels).save(folder / '00000.png')
        valid = int(((pixels != 0) & (pixels != 65535)).sum())
        self.manifest['stages'].append({'label':label,'status':'captured',
                                        'ruler_clearance_m':.7 if label=='宽' else None,
                                        'ruler_source':'合成量具','frames':[
                                            {'file':'00000.png','frame_number':number,
                                             'host_monotonic_ns':10_000_000_000+number*100_000_000,
                                             'sdk_timestamp_ms':1000+number*100,
                                             'sdk_timestamp_domain':'synthetic-clock',
                                             'valid_depth_pixels':valid}]})

    def review(self, name, *, roi=True, scope=True):
        self.manifest_file.write_text(json.dumps(self.manifest,ensure_ascii=False),encoding='utf-8')
        return run(self.manifest_file, self.roi_file if roi else None,
                   self.scope_file if scope else None, self.base/name,
                   max_age_s=.5,max_age_source='合成离线测试',fixture=True)

    def test_pending_body_yields_consumable_v2_and_ruler_sidecar(self):
        self.manifest['stages'][1]['frames'].insert(0, {'file':'missing.png',
                                                        'frame_number':0,
                                                        'host_monotonic_ns':10_000_000_000,
                                                        'sdk_timestamp_ms':900,
                                                        'sdk_timestamp_domain':'synthetic-clock'})
        report = self.review('normal')
        self.assertEqual(report['v2_count'],2)
        rows = [json.loads(line) for line in (self.base/'normal/spatial_results.v2.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([row['schema'] for row in rows], ['spatial-check-result.v2']*2)
        self.assertTrue(all(row['evidence']=='synthetic-depth-derived' and row['movement_permission'] is False for row in rows))
        self.assertTrue(all(row['verdict']=='未知' and row['body_parameters_status']=='pending' for row in rows))
        self.assertNotEqual(rows[0]['source_frame_id'],rows[1]['source_frame_id'])
        self.assertTrue(rows[0]['depth_preview'].startswith('data:image/png;base64,'))
        self.assertEqual(report['stages'][1]['selected_frame']['index'],1)
        self.assertEqual(len(report['stages'][1]['rejected_earlier_frames']),1)
        self.assertEqual(report['stages'][1]['ruler_edge_clearance_m'],.7)
        self.assertIsNotNone(report['stages'][1]['visible_surface_gap_m'])
        self.assertIsNotNone(report['stages'][1]['observed_gap_lower_bound_m'])
        self.assertIsInstance(report['stages'][1]['blocked_z_m'],list)
        self.assertIsInstance(report['stages'][1]['unknown_z_m'],list)
        self.assertEqual(report['stages'][2]['status'],'未知')

    def test_skip_no_frame_and_missing_inputs_do_not_reuse_result(self):
        self.manifest['stages'].append({'label':'窄','status':'skipped','reason':'合成跳过'})
        self.manifest['stages'].append({'label':'放回','status':'no_frames','frames':[]})
        good = self.review('good')
        self.assertEqual(good['v2_count'],2)
        self.assertIn('skipped',good['stages'][2]['reason'])
        self.assertEqual(good['stages'][3]['status'],'未知')
        missing_roi = self.review('missing_roi',roi=False)
        self.assertEqual(missing_roi['v2_count'],0)
        self.assertTrue(all(row['status']=='未知' for row in missing_roi['stages']))
        self.manifest['setup']['camera_mount']['height_m']=None
        missing_height = self.review('missing_height')
        self.assertEqual(missing_height['v2_count'],0)
        self.assertIn('高度',missing_height['floor_calibration']['reason'])
        self.manifest['setup']['camera_mount']['height_m']=1.0
        self.scope.pop('measurement_height_m')
        self.scope_file.write_text(json.dumps(self.scope,ensure_ascii=False),encoding='utf-8')
        missing_body_height = self.review('missing_body_height')
        self.assertEqual(missing_body_height['v2_count'],0)
        self.assertIn('几何检查高度',missing_body_height['scope_error'])
        missing_scope_file = run(self.manifest_file,self.roi_file,self.base/'not-present.json',
                                 self.base/'missing_scope_file',max_age_s=.5,
                                 max_age_source='合成离线测试',fixture=True)
        self.assertEqual(missing_scope_file['v2_count'],0)
        self.assertIsNotNone(missing_scope_file['scope_error'])
        self.assertTrue((self.base/'missing_scope_file/stage_summary.json').is_file())

    def test_recorded_zero_depth_is_unknown_then_new_frame_recovers(self):
        self.add_stage('窄',np.zeros((480,640),dtype=np.uint16),3)
        self.add_stage('放回',scene([(-.42,-.35,1.8,2.15,1.7),
                                   (.35,.42,1.8,2.15,1.7)]),4)
        report = self.review('missing_and_recovered')
        rows = [json.loads(line) for line in
                (self.base/'missing_and_recovered/spatial_results.v2.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(report['v2_count'],4)
        self.assertEqual(rows[2]['stage_label'],'窄')
        self.assertEqual(rows[2]['verdict'],'未知')
        self.assertIsNone(rows[2]['narrowest_observed_width_m'])
        self.assertIsNone(rows[2]['measured_edge_clearance_m'])
        self.assertEqual(rows[3]['stage_label'],'放回')
        self.assertIsNotNone(rows[3]['narrowest_observed_width_m'])
        self.assertLess(rows[2]['frame_monotonic_s'],rows[3]['frame_monotonic_s'])


if __name__=='__main__':
    unittest.main()
