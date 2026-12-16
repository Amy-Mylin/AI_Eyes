
const token='__TOKEN__';
for(const button of document.querySelectorAll('button')) {
  button.onclick=async()=> {
    const status=document.getElementById('status');
    status.textContent='正在发送操作，请等待计算盒确认';
    try {
      const response=await fetch('/action',{
        method:'POST',
        headers:{'Content-Type':'application/json','X-Stage1-Token':token},
        body:JSON.stringify({action:button.dataset.action}),
        signal:AbortSignal.timeout(4000)
      });
      if(!response.ok) throw new Error(await response.text());
    } catch(error) {
      status.textContent='连接中断，无法确认操作是否送达。请重新打开“打开阶段一验收.cmd”恢复连接；正在验收时可说“结束”。';
      button.disabled=true;
    }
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
    document.getElementById('status').textContent='与计算盒连接中断，请重新打开“打开阶段一验收.cmd”。正在验收时可说“结束”，本轮最多3分钟。';
    for(const button of document.querySelectorAll('button')) button.disabled=true;
  }
},700);
