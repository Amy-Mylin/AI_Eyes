"""在私有 PipeWire 图核对产品收音和输出驱动，不连接桌面声卡、耳机或摄像头。"""
import asyncio, json, math, os, sys, tempfile
from array import array
from pathlib import Path
from subprocess import Popen, DEVNULL, TimeoutExpired
import time

WORK=Path('/home/mylin/Desktop/Eyes/online_realtime')
NAME='eyes-virtual-only'
CONF="""
context.properties = { core.daemon = true core.name = eyes-virtual-only }
context.spa-libs = {
    audio.convert.* = audioconvert/libspa-audioconvert
    audiotestsrc = audiotestsrc/libspa-audiotestsrc
    support.* = support/libspa-support
}
context.modules = [
    { name = libpipewire-module-protocol-native }
    { name = libpipewire-module-metadata }
    { name = libpipewire-module-spa-node-factory }
    { name = libpipewire-module-client-node }
    { name = libpipewire-module-access }
    { name = libpipewire-module-adapter }
    { name = libpipewire-module-link-factory }
    { name = libpipewire-module-session-manager }
]
context.objects = [
    { factory = metadata args = { metadata.name = default } }
    { factory = spa-node-factory args = { factory.name = support.node.driver node.name = Dummy-Driver priority.driver = 20000 } }
    { factory = adapter args = {
        factory.name = support.null-audio-sink node.name = eyes-test-sink media.class = Audio/Sink
        audio.position = [ MONO ] adapter.auto-port-config = { mode = dsp monitor = true position = preserve }
    } }
    { factory = adapter args = {
        factory.name = audiotestsrc node.name = eyes-test-source media.class = Audio/Source
        audio.position = [ MONO ] adapter.auto-port-config = { mode = dsp position = preserve }
    } }
]
"""

async def run(folder):
    sys.path.insert(0,'/home/mylin/Desktop/A_Eyes_Online')
    from media import Gst, Media, Player, command
    items=json.loads(await command('pw-dump','-N'))
    props=lambda i: (i.get('info') or {}).get('props') or {}
    nodes={props(i).get('node.name'): (i['id'],str(props(i)['object.serial'])) for i in items
           if i.get('type','').endswith(':Node')}
    assert set(nodes) <= {'Dummy-Driver','eyes-test-source','eyes-test-sink'}, set(nodes)
    m=Media(); m.routes={'Audio/Source':nodes['eyes-test-source'][1], 'Audio/Sink':nodes['eyes-test-sink'][1]}
    player=Player(m.routes['Audio/Sink'])
    chunks=m.chunks()
    try:
        raw=await asyncio.wait_for(anext(chunks),5)
        peak=max(abs(x) for x in array('h',raw))
        assert len(raw)==3200 and peak>0,(len(raw),peak)
        signal=array('h',(round(2800*math.sin(i*2*math.pi*421/24000)) for i in range(48000))).tobytes()
        player.push('virtual_answer',signal)
        before=time.monotonic()
        active_links = []
        for attempt in range(12):
            await asyncio.sleep(.08)
            graph=json.loads(await command('pw-dump','-N'))
            links=[j['info'] for j in graph if j.get('type','').endswith(':Link') and (j.get('info') or {}).get('state')=='active']
            if (any(x['output-node-id']==nodes['eyes-test-source'][0] for x in links) and
                any(x['input-node-id']==nodes['eyes-test-sink'][0] for x in links)):
                active_links=links
                break
        assert active_links,'no active links on virtual endpoints'
        player.finish('virtual_answer')
        while time.monotonic()-before<6:
            receipt=player.poll()
            if receipt: break
            await asyncio.sleep(.03)
        else:
            raise RuntimeError('no PipeWire playback end')
        assert receipt['bytes']==len(signal)
        # 新画面与失效判定复用盒端方法，图像来自测试源。
        m.camera=Gst.parse_launch('videotestsrc is-live=true ! video/x-raw,width=640,height=480,framerate=15/1 '
            '! videorate drop-only=true ! video/x-raw,framerate=5/1 ! videoconvert ! jpegenc quality=72 '
            '! appsink name=pic sync=false max-buffers=1 drop=true')
        m.camera.set_state(Gst.State.PLAYING)
        img=None
        for _ in range(20):
            await asyncio.sleep(.05)
            img=m.frame()
            if img:break
        assert img and img[1].startswith(b'\xff\xd8') and len(img[1])<192*1024
        m.camera.set_state(Gst.State.NULL)
        await asyncio.sleep(.9)
        assert m.frame() is None,'stale preview reused'
        evidence=dict(mode='private_box_graph_only_no_physical_device',source='software test oscillator',
                      sink='private null audio sink',capture_bytes=len(raw),capture_peak=peak,active_links=len(active_links),
                      output_pcm_bytes=receipt['bytes'], test_jpeg_bytes=len(img[1]),stale_frame_rejected=True)
        print(json.dumps(evidence))
        (WORK/'results'/'media_check.json').write_text(json.dumps(evidence,indent=2))
    finally:
        await chunks.aclose()
        player.clear(); m.close()

def main(probe=run, config=CONF, log_name='media_check_driver.log'):
    with tempfile.TemporaryDirectory(prefix='pw-',dir=WORK/'.cache') as root:
        p=Path(root); conf=p/'private.conf'; conf.write_text(config)
        os.environ.update(PIPEWIRE_RUNTIME_DIR=root, XDG_RUNTIME_DIR=root, PIPEWIRE_REMOTE=NAME,
                          XDG_CONFIG_HOME=root,XDG_CACHE_HOME=root,XDG_STATE_HOME=root)
        logfile=WORK/'results'/log_name
        with logfile.open('wb') as log:
            server=Popen(['pipewire','-c',str(conf)],stderr=log,stdout=DEVNULL)
            policy=None
            try:
                for _ in range(50):
                    if (p/NAME).is_socket():break
                    time.sleep(.04)
                assert (p/NAME).is_socket(),'the private audio server failed to start'
                policy=Popen(['wireplumber','-c','policy.conf'],stderr=log,stdout=DEVNULL)
                time.sleep(.5)
                asyncio.run(probe(p))
            finally:
                for proc in (policy,server):
                    if proc and proc.poll() is None:
                        proc.terminate()
                        try:proc.wait(timeout=2)
                        except TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main()
