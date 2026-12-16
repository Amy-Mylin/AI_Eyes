// 电脑音频只在选中电脑模式并开始对话后打开。
const el = id => document.getElementById(id);
const state = (text, detail) => { el('status').textContent = text; el('hint').textContent = detail; };
let ws, active = false, showing = false, poll = 0, owner = false, loading = false, stopping = false, configured = false, boxAvailable = false, testingMic = false;
let computerAudio;
let targetNotice = '';
function clearTargetNotice() {
  if (targetNotice && el('notice').textContent === targetNotice) el('notice').textContent = '';
  targetNotice = '';
  if (showing) el('camstate').textContent = '计算盒 · 实时预览';
}
function showTargetResult(e) {
  const count = e.chair_comparison?.checks?.length || 0;
  if (Number.isFinite(e.distance_m) && e.verified_depth_seq != null)
    targetNotice = '盒端已测到' + e.object_name + '的距离。';
  else if (count)
    targetNotice = '本轮检查了 ' + count + ' 把椅子，暂未确认距离。';
  else if (e.object_name && ['target_center','target_side','target_uncertain','distance_unknown'].includes(e.prompt))
    targetNotice = '本轮定位的物体是' + e.object_name + '。';
  else
    targetNotice = '本轮还没有确认目标。';
  el('notice').textContent = targetNotice;
}
const useComputer = () => el('audio-source').value === 'computer';
function capabilities(local = '待开始', depth = 'off', cloud = 'idle') {
  const depths = {off:'未开启', receiving:'有数据', color_only:'无数据，仅彩色', unavailable:'暂无有效数据'};
  const clouds = {idle: configured ? '待连接' : '未配置', connecting:'连接中', connected:'已连接', unavailable:'暂不可用'};
  el('capabilities').textContent = '本地语音' + local + ' · 深度' + depths[depth] + ' · 千问' + clouds[cloud];
}
function buttons() {
  el('start').disabled = active || loading || stopping || !boxAvailable;
  el('audio-source').disabled = active || loading || stopping;
  el('mic-test').hidden = useComputer();
  el('mic-own').closest('label').hidden = useComputer();
  el('mic-test').disabled = active || loading || stopping || !boxAvailable || useComputer();
  el('mic-own').disabled = active || loading || stopping || useComputer();
  el('cancel').disabled = !active || stopping || testingMic;
  el('end').disabled = !(active || showing || loading) || stopping;
  el('preview').disabled = active || showing || loading || stopping || !el('vision').checked;
}
function send(type) {
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type, vision:el('vision').checked,
    ...(type==='start'?{audio_source:useComputer()?'computer':'box_headset'}:{}),
    ...(type==='mic_check'?{playback:el('mic-own').checked,compare_input:el('mic-own').checked}:{})}));
}
function showFrame(on) {
  showing = on;
  if (poll) { clearInterval(poll); poll = 0; }
  if (on) {
    let waiting = false, generation = Symbol(); el('pic').generation = generation;
    const fetchFrame = async () => {
      if (waiting || !showing) return;
      waiting = true;
      try {
        const r = await fetch('/frame', {cache:'no-store'});
        if (r.status === 200 && showing && el('pic').generation === generation) {
          const b = await r.blob();
          if (!showing || el('pic').generation !== generation) return;
          const old = el('pic').src;
          el('pic').src = URL.createObjectURL(b); if (old.startsWith('blob:')) URL.revokeObjectURL(old);
          el('pic').hidden = false; el('empty').hidden = true;
        } else if (showing && el('pic').generation === generation) {
          el('pic').hidden = true; el('empty').hidden = false;
        }
      } catch {} finally { waiting = false; }
    };
    poll = setInterval(fetchFrame, 330); fetchFrame(); el('camstate').textContent = '计算盒 · 实时预览';
  } else {
    el('pic').generation = null;
    if (el('pic').src.startsWith('blob:')) URL.revokeObjectURL(el('pic').src);
    el('pic').removeAttribute('src'); el('pic').hidden = true; el('empty').hidden = false;
    el('camstate').textContent = '盒端摄像头未开启';
  }
  buttons();
}
function bubble(who, text, id) {
  if (!text) return;
  el('messages').querySelector('.welcome')?.remove();
  const b = document.createElement('div'); b.className = 'bubble '+who; b.textContent = text;
  if (id) b.dataset.reply = id;
  el('messages').appendChild(b); el('messages').scrollTop = el('messages').scrollHeight;
}
function reset() {
  computerAudio?.close();
  computerAudio = null;
  active = loading = stopping = testingMic = false; showFrame(false); el('bars').classList.remove('active');
  el('mic-meter').hidden = true;
  el('vision').disabled = false;
  capabilities();
  el('start').textContent = '开始对话'; state('已结束', '设备已释放，想聊可以再开始'); buttons();
}
function connect(action) {
  if (ws?.readyState === WebSocket.OPEN) { send(action); return; }
  if (ws?.readyState === WebSocket.CONNECTING) return;
  const connection = new WebSocket('ws://'+location.host+'/control'); ws = connection;
  connection.binaryType = 'arraybuffer';
  let sawPanel = false;
  connection.onmessage = ({data}) => {
    if (connection !== ws) return;
    if (data instanceof ArrayBuffer) {
      computerAudio?.play(data);
      return;
    }
    const e = JSON.parse(data);
    switch (e.type) {
      case 'panel': sawPanel = owner = boxAvailable = true; configured = e.configured; capabilities(); send(stopping?'end':action); break;
      case 'capabilities': capabilities('就绪', e.depth, e.cloud); break;
      case 'preview': loading = false; showFrame(true); state('预览中', '只在本地预览，不发给千问'); break;
      case 'starting': state('准备中', useComputer()?'正在连接电脑音频和盒端语音识别':'正在准备耳机和盒端语音识别'); break;
      case 'pc_play': computerAudio?.begin(e.serial); break;
      case 'pc_play_end': computerAudio?.finish(e.serial); break;
      case 'pc_play_cancel': computerAudio?.cancel(e.serial); break;
      case 'mic_ready':
        active = true; loading = false; showFrame(false); el('mic-meter').hidden = false; el('vision').disabled=true;
        el('messages').replaceChildren(); el('latency').textContent = ''; state('现在说话','请用平常音量说话');
        el('notice').textContent=e.compare_input?'用平常音量说一句。关麦后依次听参考音、你的原声、处理后的声音。':
          e.playback?'请说「纸箱离我多远」，关麦后播放参考音和原声。':'先说「眼前有什么」，停一秒，再说「纸箱离我多远」。'; break;
      case 'mic_level':
        el('mic-meter').value=e.rms; el('hint').textContent='输入 '+e.rms+' dBFS，剩余 '+e.seconds+' 秒'; break;
      case 'mic_words': bubble('user',e.text); break;
      case 'mic_playing': el('mic-meter').hidden=true;
        state('正在回听',({reference:'第一段 · 固定参考音「看到了纸箱」',own:'第二段 · 你的原声',
          cleaned:'第三段 · 同一句处理后的声音'})[e.part]); break;
      case 'mic_result':
        el('notice').textContent='试麦完成，识别到 '+e.phrases.length+' 句，输入峰值 '+e.peak_dbfs+' dBFS。'; break;
      case 'ready':
        active = true; loading = false; el('start').textContent = '对话进行中'; el('bars').classList.add('active');
        el('messages').replaceChildren(); el('latency').textContent = ''; el('notice').textContent = '站定并朝前后，可以问「前面挡住了吗？」';
        showFrame(el('vision').checked); state('正在听', '直接说话，小鹿会接话'); break;
      case 'speech_started': clearTargetNotice(); state('你在说话', '小鹿正在听'); break;
      case 'partial_text': if (active && el('status').textContent === '你在说话') el('hint').textContent = e.text; break;
      case 'frame_sent': el('camstate').textContent = '本轮新画面已发给千问'; break;
      case 'target_locating': state('正在思考','千问定位物体，盒子核对深度'); break;
      case 'target_result': showTargetResult(e); break;
      case 'frame_reused': el('notice').textContent = '这次回答沿用刚才的画面。'; break;
      case 'speech_stopped': state('正在思考', '正在准备回答'); break;
      case 'tool_result': if (e.tool === 'volume') {
        const before = e.before == null ? '未读到' : e.before + '%';
        const after = e.after == null ? '未确认' : e.after + '%';
        el('notice').textContent = '耳机音量 ' + before + ' → ' + after;
      } break;
      case 'cloud_routed': state('正在思考', e.route === 'cloud_vision' ? '已交给千问看景' : '已交给千问回答'); break;
      case 'first_audio':
        state('小鹿在说', e.source === 'local' ? '可说「停止播报」或点「打断回答」' : '可以插话或点「打断回答」');
        if (e.after_vad_ms != null) el('latency').textContent = '本地句末后 '+(e.after_vad_ms/1000).toFixed(2)+' 秒准备播报'; break;
      case 'user_text': clearTargetNotice(); bubble('user',e.text); break;
      case 'answer': bubble('assistant',e.text,e.id); break;
      case 'interrupt':
        if (e.id && e.reason) {
          const b = [...el('messages').children].find(node => node.dataset.reply === e.id);
          if (b) b.textContent = e.reason === 'depth_changed' ? '上一条深度结论已撤回。' : b.textContent + '（播报已中止）';
        }
        if (active) state('正在听','可以接着说'); break;
      case 'playback_drained': if (active) state('正在听','可以接着说'); break;
      case 'notice': el('notice').textContent = e.text; break;
      case 'error': el('notice').textContent = e.text; reset(); connection.close(); break;
      case 'ended': reset(); break;
      case 'stopped': reset(); connection.close(); break;
    }
    buttons();
  };
  connection.onclose = () => {
    if (ws !== connection) return;
    if (!sawPanel) el('notice').textContent = '未能取得盒子控制权。请先结束其他正在试用的页面，再试一次。';
    else if (active || loading) el('notice').textContent = '与盒子的连接已断开，本轮结束。';
    ws = null; owner = false; reset();
  };
}
function failComputerAudio(message) {
  el('notice').textContent = message;
  send('end');
  reset();
  ws?.close();
}

el('start').onclick = async () => {
  loading = true;
  buttons();
  if (useComputer()) {
    state('准备中','正在打开电脑麦克风');
    el('notice').textContent = '请在浏览器中允许麦克风。声音会从 Windows 当前输出设备播放。';
    const audio = new ComputerAudio(
      data => {
        if (computerAudio !== audio || !active || stopping || ws?.readyState !== WebSocket.OPEN) return;
        if (ws.bufferedAmount > 32000) {
          failComputerAudio('传送电脑音频已积压，请检查与盒子的连接后重试。');
          return;
        }
        ws.send(data);
      },
      (serial, bytes) => {
        if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type:'pc_played',serial,bytes}));
      },
      failComputerAudio
    );
    computerAudio = audio;
    try {
      await audio.open();
    } catch (error) {
      if (computerAudio === audio) failComputerAudio(error.name==='NotAllowedError'
        ? '请在浏览器和 Windows 中允许麦克风，再点开始。'
        : '无法开启电脑音频。' + (error.name==='NotFoundError' ? '请检查 Windows 的输入设备。' : error.message));
      return;
    }
    if (computerAudio !== audio) return;
  } else {
    el('notice').textContent='正在检查盒端耳机…';
  }
  connect('start');
};
el('audio-source').onchange = () => {
  el('hint').textContent = useComputer() ? '使用 Windows 当前的麦克风和扬声器' : '声音从盒端耳机播放';
  buttons();
};
el('mic-test').onclick = () => { loading=testingMic=true; state('准备试麦','正在接通倍思麦克风'); buttons(); connect('mic_check'); };
el('preview').onclick = () => { loading = true; buttons(); connect('preview'); };
el('vision').onchange = () => { send('settings'); showFrame(active && el('vision').checked); };
el('cancel').onclick = () => { computerAudio?.cancel(); send('cancel'); };
el('end').onclick = () => {
  computerAudio?.close();
  if (ws?.readyState !== WebSocket.OPEN && ws?.readyState !== WebSocket.CONNECTING) { reset(); return; }
  stopping = true; buttons(); send('end');
};
window.addEventListener('pagehide', () => { computerAudio?.close(); send('end'); ws?.close(); });
fetch('/api/status').then(r=>r.json()).then(s=>{
  boxAvailable = s.app === 'ai-eyes-box-online'; configured = s.configured;
  el('config').textContent = boxAvailable ? '已连接计算盒' : '未连上计算盒'; capabilities(); buttons();
}).catch(()=>{el('config').textContent='未连上计算盒';});
