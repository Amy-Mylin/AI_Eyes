"""音频模式准备只选择明确设备，全部使用隔离快照。"""
import unittest

from headset_profile import prepare_profile, select_profile


class ProfileTest(unittest.TestCase):
    def test_known_mac_profile_and_no_prepare_are_explicit(self):
        config = {'bluetooth_mac': '41:AA:00:FD:41:18'}
        snapshot = [{'id': 31, 'type': 'PipeWire:Interface:Device', 'info': {
            'props': {'device.api': 'bluez5', 'api.bluez5.address': config['bluetooth_mac']},
            'params': {'Profile': [{'name': 'a2dp-sink'}],
                'EnumProfile': [{'name': 'headset-head-unit-msbc', 'index': 261,
                                 'available': 'yes'}]}}}]
        self.assertEqual(select_profile(config,snapshot),
                         (31,261,'a2dp-sink','headset-head-unit-msbc'))
        self.assertEqual(prepare_profile(config,lambda: self.fail('未授权读取或切换')),
                         {'changed':False,'requested':False})
        config['bluetooth_mac'] = '00:00:00:00:00:00'
        with self.assertRaises(RuntimeError):
            select_profile(config,snapshot)


if __name__=='__main__':
    unittest.main()
