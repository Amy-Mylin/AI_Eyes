"""用户显式开始后，为配置指定的蓝牙耳机准备双向通话模式。"""
import os
import subprocess
import time


def select_profile(config, snapshot):
    mac = config['bluetooth_mac']
    devices = []
    for item in snapshot:
        props = (item.get('info') or {}).get('props') or {}
        if (str(item.get('type', '')).endswith(':Device')
                and props.get('device.api') == 'bluez5'
                and str(props.get('api.bluez5.address', '')).upper() == mac):
            devices.append(item)
    if len(devices) != 1:
        raise RuntimeError('指定蓝牙耳机尚未连接到当前音频会话')
    item = devices[0]
    params = item['info'].get('params') or {}
    target = config.get('headset_profile_name', 'headset-head-unit-msbc')
    candidates = [value for value in params.get('EnumProfile', [])
                  if value.get('name') == target and value.get('available') == 'yes']
    if len(candidates) != 1:
        raise RuntimeError('指定耳机当前未提供已配置的双向通话模式')
    current = (params.get('Profile') or [{}])[0].get('name')
    return item['id'], candidates[0]['index'], current, target


def prepare_profile(config, dump, *, run=subprocess.run):
    if config.get('prepare_headset_profile') is not True:
        return {'changed': False, 'requested': False}
    if config.get('sink_profile') != 'headset-head-unit':
        raise ValueError('双向准备只适用于已明确配置的蓝牙通话输出')
    device, index, before, target = select_profile(config, dump())
    if before == target:
        return {'requested': True, 'changed': False, 'profile': target}
    env = dict(os.environ, XDG_RUNTIME_DIR=f'/run/user/{os.getuid()}')
    run(['wpctl', 'set-profile', str(device), str(index)], env=env,
        check=True, capture_output=True, text=True, timeout=3)
    until = time.monotonic()+2
    while time.monotonic() < until:
        current = dump()
        same_device, _, active, _ = select_profile(config, current)
        if same_device == device and active == target:
            return {'requested': True, 'changed': True, 'previousProfile': before,
                    'profile': target, 'bluetoothMac': config['bluetooth_mac']}
        time.sleep(.05)
    raise RuntimeError('蓝牙通话模式切换尚未完成，请核对耳机连接')
