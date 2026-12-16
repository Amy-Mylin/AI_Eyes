
const token='__TOKEN__';
for(const button of document.querySelectorAll('button')) {
  button.onclick=async()=> {
    const response=await fetch('/action',{
      method:'POST',
      headers:{'Content-Type':'application/json','X-Stage1-Token':token},
      body:JSON.stringify({action:button.dataset.action})
    });
    if(!response.ok) document.getElementById('status').textContent=await response.text();
  };
}
setInterval(async()=> {
  try {
    const state=await(await fetch('/state')).json();
    document.getElementById('status').textContent=state.text;
    document.getElementById('detail').textContent=[
      '相机：'+(state.camera?'已开启':'未开启'),
      '麦克风：'+(state.microphone?'已就绪':'未开启或等待检查'),
      '本轮画面：'+(state.seq||0),
      '当前辨认：'+(state.naming?.name||'尚无有效名称'),
      '最近追问：'+(state.query||'无'),
      state.control_warning||''
    ].filter(Boolean).join('\n');
    for(const button of document.querySelectorAll('button')) {
      const action=button.dataset.action;
      button.disabled=action==='start'?!state.can_start:
        !['starting','observing','paused','ending'].includes(state.phase);
    }
    if(state.camera) document.getElementById('frame').src='/frame?t='+Date.now();
  } catch(error) {
    document.getElementById('status').textContent='连接中断，请由保护人员结束或等待自动结束';
  }
},700);
