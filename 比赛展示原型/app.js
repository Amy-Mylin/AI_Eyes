(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {frames, scene} = globalThis.DEMO;
  const labels = {3435:'补充观察',3439:'首次停步',3580:'播报取消'};
  const evidence = {
    3435:['补充观察','当前帧尚未确认中央近表面。'],
    3439:['近表面投影','复核点落在正前方办公椅的椅背。'],
    3580:['近表面在彩色视野外','本帧彩色图中无法确定近点对应的物体。']
  };
  let index = frames.findIndex(f=>f.seq===3439);
  let showMask = true;
  const node = (tag, text) => {const n=document.createElement(tag);n.textContent=text;return n;};
  function selection() {
    const f=frames[index];
    const frameClock=f.capturedAtLocal.slice(11,23);
    $('events').querySelectorAll('button').forEach((button,i)=>button.setAttribute('aria-pressed',String(i===index)));
    $('rgb').src=f.rgb;
    $('depth').src=f.depth;
    $('seq').textContent='#'+String(f.seq).padStart(6,'0');
    const overlay=$('overlay');
    overlay.hidden=!f.overlay;
    overlay.textContent='投影点 · '+(showMask?'开':'关');
    overlay.setAttribute('aria-pressed',String(showMask));
    $('mask').hidden=!showMask||!f.overlay;
    if(f.overlay) $('mask').src=f.overlay;else $('mask').removeAttribute('src');
    $('caption').textContent=evidence[f.seq][0];
    $('captionDetail').textContent=evidence[f.seq][1];
    $('depthSvg').toggleAttribute('hidden',!f.bbox);
    if(f.bbox){
      const [x,y,r,b]=f.bbox;
      Object.entries({x,y,width:r-x,height:b-y}).forEach(([k,v])=>$('box').setAttribute(k,v));
    }
    $('meters').textContent=Number.isFinite(f.depthM)?f.depthM.toFixed(3):'—';
    $('spaceState').textContent=f.bbox?'中央近表面':'依据不足';
    $('spaceNote').textContent=f.bbox?'深度框内记录值，沿镜头轴向':'本帧距离未确认';
    $('phrase').textContent=f.spoken||'补充观察';
    const rec=f.receipt;
    $('receipt').textContent=rec==='completed'?'设备回执 · 已完播':rec==='cancelled'?'设备回执 · 已取消':'无同帧播放回执';
    $('receipt').className='tag '+(rec==='completed'?'ok':rec==='cancelled'?'amber':'');
    $('cueText').textContent='观察记录　'+f.text;
    $('audioFacts').textContent=f.spoken?'观测至起播 '+f.latencyMs+' ms　／　'+(rec==='completed'?'起播至完成 ':'起播至取消 ')+f.playedMs+' ms':'观察文字已记录，本帧无关联语音事件。';
    $('time').textContent=frameClock;
    $('legend').textContent='0.3–4 m · 橙近 / 蓝远 / 灰缺测';
    $('logItems').replaceChildren(...[
      frameClock+'　佩戴实拍　·　源观察 '+f.seq+'，彩色原帧 '+f.colorFrame+'，深度原帧 '+f.depthFrame+'。',
      '空间检查　·　'+f.text,
      ...(f.spoken?['播放器　·　设备写入开始，距观测 '+f.latencyMs+' ms。','播放器　·　'+(rec==='completed'?'完成':'取消')+'，距起播 '+f.playedMs+' ms。']:['播放器　·　没有关联本帧的回执。'])
    ].map(s=>node('li',s)));
  }
  frames.forEach((f,i)=>{
    const b=node('button','');b.type='button';
    const thumb = document.createElement('img'); thumb.src=f.rgb; thumb.alt='';
    const label=node('span',''); const number=node('small','#'+String(f.seq).padStart(6,'0'));
    number.className='event-no'; label.append(number,node('span',labels[f.seq]));
    b.append(thumb,label);
    b.addEventListener('click',()=>{index=i;selection()});
    $('events').append(b);
  });
  $('overlay').onclick=()=>{showMask=!showMask;selection()};
  $('logs').onclick=()=>{const open=$('logPanel').hidden;$('logPanel').hidden=!open;$('logs').setAttribute('aria-expanded',String(open));if(open)$('logPanel').scrollIntoView({block:'nearest'})};
  const dialog=$('dialog'),body=$('dialogBody');
  function modal(title,children){
    $('dialogTitle').textContent=title;body.replaceChildren(...children);dialog.showModal();
  }
  $('sources').onclick=()=>{
    const s=node('a','打开完整素材清单');s.href='sources.html';
    modal('素材与记录',[
      node('h3','佩戴画面、深度与系统提示'),
      node('p','2026 年 11 月 15 日首次佩戴短试。默认展示第 3439 帧，彩色画面、深度近块和播放器回执按同一源观察序号关联。亮色投影点来自存档彩深标定的事后复核。'),
      node('h3','播放与时间'),node('p','保留设备写入起播、完成或取消的回执。佩戴者确认听到首个完整的“停”。页面不播放合成音频。帧时间取深度 SDK 原时间戳，转换到 UTC+8。'),
      node('h3','高斯重建'),node('p','2026 年 11 月 9 日 16:54 的室内移动采集。该栏单独查看局部外观，未绑定本次佩戴位置。'),s
    ]);
  };
  $('sceneOpen').onclick=()=>{
    const vid=document.createElement('video');vid.controls=true;vid.playsInline=true;
    if(scene.video)vid.src=scene.video;vid.poster=scene.image;vid.preload='metadata';
    modal('独立场景 · 三维重建回看',[
      node('p','2026.11.09 16:54　D435i 室内移动采集'),
      ...(scene.video?[vid,node('p','已有同轨迹渲染短片，左为点云，右为高斯重建。点击播放查看历史视角变化。')]:[Object.assign(document.createElement('img'),{src:scene.image,alt:'历史高斯渲染'})]),
      node('p','来源批次 20261109_165408。此视图没有本次佩戴者的位置或路线叠加。')
    ]);
  };
  $('sceneImg').src=scene.image;
  $('closeDialog').onclick=()=>dialog.close();
  dialog.addEventListener('close',()=>body.querySelector('video')?.pause());
  dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
  $('full').onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
    catch{$('full').title='可使用浏览器 F11 全屏'}
  };
  document.addEventListener('fullscreenchange',()=>$('full').setAttribute('aria-label',document.fullscreenElement?'退出全屏':'进入全屏'));
  selection();
})();
