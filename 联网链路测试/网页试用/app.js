const $=id=>document.getElementById(id);
let camera=null,microphone=null,context=null,node=null,source=null,socket=null;
let connected=false,starting=false,closing=false,nextPlay=0,currentResponse=null;
const playing=new Set(),cancelled=new Set(),bubbles=new Map();
function note(text){$('notice').textContent=text;}
function state(text){$('status').textContent=text;}
function send(message){if(socket?.readyState===WebSocket.OPEN)socket.send(JSON.stringify(message));}
function clearAudio(){for(const audio of playing){try{audio.stop();}catch{}}playing.clear();nextPlay=0;}
function bubble(role,text,key){
  document.querySelector('.welcome')?.remove();
  let element=bubbles.get(key);
  if(!element){element=document.createElement('div');element.className='bubble '+role;$('messages').append(element);bubbles.set(key,element);}
  element.textContent=text;$('messages').scrollTop=$('messages').scrollHeight;return element;
}
async function listCameras(){
  const devices=await navigator.mediaDevices.enumerateDevices();const select=$('cameras'),old=select.value;select.replaceChildren();
  for(const device of devices.filter(d=>d.kind==='videoinput')){const option=new Option(device.label||`摄像头 ${select.length+1}`,device.deviceId);select.add(option);}
  if(old&&[...select.options].some(o=>o.value===old))select.value=old;
}
async function preview(){
  const id=$('cameras').value;
  const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},...(id?{deviceId:{exact:id}}:{})},audio:false});
  camera?.getTracks().forEach(t=>t.stop());camera=stream;$('video').srcObject=stream;await $('video').play();
  $('empty').hidden=true;$('empty').style.display='none';$('camState').textContent='本机摄像头 · 预览中';$('camDot').style.background='#568b59';$('preview').textContent='重新开启';
  await listCameras();
  stream.getVideoTracks()[0].addEventListener('ended',()=>{if(!closing)note('摄像头已断开，请重新开启。');});
}
function snapshot(turn){
  if(!camera||$('video').readyState<2){note('还没有取得摄像头画面，请开启摄像头或关闭看景对话。');return;}
  const canvas=document.createElement('canvas'),video=$('video');
  const scale=Math.min(640/video.videoWidth,480/video.videoHeight,1);
  canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  const jpeg=canvas.toDataURL('image/jpeg',.72).split(',')[1];
  if(jpeg.length<=256*1024)send({type:'frame',turn,data:jpeg});else note('画面过大，本轮没有发送，请重新提问。');
}
function playPcm(data,id){
  if(cancelled.has(id)||!context)return;
  const binary=atob(data),raw=new Uint8Array(binary.length);for(let i=0;i<binary.length;i++)raw[i]=binary.charCodeAt(i);
  const view=new DataView(raw.buffer),buffer=context.createBuffer(1,raw.length/2,24000),samples=buffer.getChannelData(0);
  for(let i=0;i<samples.length;i++)samples[i]=view.getInt16(i*2,true)/32768;
  const audio=context.createBufferSource();audio.buffer=buffer;audio.connect(context.destination);
  nextPlay=Math.max(context.currentTime+.04,nextPlay);audio.start(nextPlay);nextPlay+=buffer.duration;playing.add(audio);
  audio.onended=()=>{playing.delete(audio);if(!playing.size&&connected){state('正在听');$('hint').textContent='继续说话即可，也可以问眼前的画面';}};
}
async function start(){
  if(connected||starting)return;starting=true;$('start').disabled=true;
  try{
    if($('vision').checked&&!camera)await preview();
    context=new AudioContext();await context.resume();
    microphone=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
    source=context.createMediaStreamSource(microphone);await context.audioWorklet.addModule('/audio-worklet.js');
    node=new AudioWorkletNode(context,'microphone-pcm');const silent=context.createGain();silent.gain.value=0;
    source.connect(node);node.connect(silent);silent.connect(context.destination);
    node.port.onmessage=event=>{
      if(!connected||socket?.readyState!==WebSocket.OPEN)return;
      if(socket.bufferedAmount>1000000){note('网络发送积压，已结束本轮，请稍后重试。');end();return;}
      const raw=new Uint8Array(event.data);let text='';for(const value of raw)text+=String.fromCharCode(value);
      send({type:'audio',data:btoa(text)});
    };
    state('连接中');socket=new WebSocket(`ws://${location.host}/ws`);
    socket.onopen=()=>send({type:'settings',vision:$('vision').checked});
    socket.onmessage=event=>{
      const data=JSON.parse(event.data);
      if(data.type==='ready'){
        connected=true;starting=false;state('正在听');$('hint').textContent='直接说话，小鹿会自动接话';$('bars').classList.add('active');
        $('start').textContent='对话进行中';$('end').disabled=false;$('cancel').disabled=false;note('已连接。你可以说：“你好”，或“画面中央是什么？”');
      }else if(data.type==='speech_started'){
        if(currentResponse)cancelled.add(currentResponse);clearAudio();state('你在说话');$('hint').textContent='小鹿正在听';
        if(data.need_frame)snapshot(data.turn);
      }else if(data.type==='speech_stopped'){state('正在思考');$('hint').textContent='正在准备回答';}
      else if(data.type==='response'){currentResponse=data.id;}
      else if(data.type==='audio'){state('小鹿在说');$('hint').textContent='可以插话，或点击“打断回答”';playPcm(data.data,data.id);}
      else if(data.type==='text_delta'){
        if(cancelled.has(data.id))return;const old=bubbles.get(data.id)?.textContent||'';bubble('assistant',old+data.text,data.id);
      }else if(data.type==='text_done'){if(!cancelled.has(data.id))bubble('assistant',data.text,data.id);}
      else if(data.type==='user_text'){bubble('user',data.text,'u_'+crypto.randomUUID());}
      else if(data.type==='interrupt'){if(currentResponse)cancelled.add(currentResponse);clearAudio();state('正在听');}
      else if(data.type==='latency'&&data.ms!==null){$('latency').textContent=`音频返回 ${(data.ms/1000).toFixed(2)}秒`;}
      else if(data.type==='frame_sent'){$('camState').textContent='本轮画面已发送给千问';}
      else if(data.type==='notice'){note(data.text);}
      else if(data.type==='error'){note(data.text);end(true);}
    };
    socket.onerror=()=>note('连接失败，请检查本机服务和网络，再点击开始。');
    socket.onclose=()=>{if(!closing&&(connected||starting)){note('会话已结束。需要时可重新开始。');end(true);}};
  }catch(error){note(error.name==='NotAllowedError'?'请允许摄像头和麦克风权限后重试。':`无法开始：${error.message}`);await end(true);}
}
async function end(keepNote=false){
  if(closing)return;closing=true;connected=false;starting=false;send({type:'end'});socket?.close();socket=null;
  clearAudio();node?.disconnect();source?.disconnect();node=null;source=null;
  microphone?.getTracks().forEach(t=>t.stop());camera?.getTracks().forEach(t=>t.stop());microphone=null;camera=null;
  if(context){await context.close();context=null;}
  $('video').srcObject=null;$('empty').style.display='flex';$('camState').textContent='摄像头未开启';$('camDot').style.background='#9aa69c';
  state('已结束');$('hint').textContent='摄像头、麦克风和云端连接已关闭';$('bars').classList.remove('active');
  $('start').disabled=false;$('start').textContent='开始对话';$('end').disabled=true;$('cancel').disabled=true;
  if(!keepNote)note('已结束。再次开始会建立新的对话。');closing=false;
}
$('preview').onclick=()=>preview().catch(e=>note(`无法开启摄像头：${e.message}`));
$('cameras').onchange=()=>{if(camera)preview().catch(e=>note(e.message));};
$('start').onclick=start;$('end').onclick=()=>end();
$('cancel').onclick=()=>{if(currentResponse)cancelled.add(currentResponse);clearAudio();send({type:'cancel'});state('正在听');};
$('vision').onchange=()=>{send({type:'settings',vision:$('vision').checked});note($('vision').checked?'看景模式：每次开口发送一张当前画面。':'纯语音聊天：不发送摄像头画面。');};
window.addEventListener('pagehide',()=>{connected=false;send({type:'end'});socket?.close();microphone?.getTracks().forEach(t=>t.stop());camera?.getTracks().forEach(t=>t.stop());context?.close();});
fetch('/api/status').then(r=>r.json()).then(data=>{$('config').textContent=data.configured?'百炼配置已就绪':'百炼配置未齐全';if(!data.configured)$('start').disabled=true;}).catch(()=>{$('config').textContent='本机服务未连接';});
