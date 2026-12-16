// 主控仅用本机合成通知和假音频时钟。按网页单个在途请求的节奏复核转发抖动。
const fs=require('node:fs'), path=require('node:path'), cryptoNode=require('node:crypto');
if (!global.crypto) global.crypto=cryptoNode.webcrypto;
const dir=path.resolve('A_Eyes_Online/联网链路测试/整机联调/原地实听准备/电脑音频实听');
const {TrialAudio,STOP_SHA}=require(path.join(dir,'app.js'));
const timings=JSON.parse(fs.readFileSync(process.argv[2],'utf8').replace(/^\uFEFF/,''));
const packets=JSON.parse(fs.readFileSync(0,'utf8').replace(/^\uFEFF/,''));
const base=packets[0].sent_ns;
const dt=x=>(x-base)/1e6;
const rtts=timings.get_ms.slice(1).map(t=>Math.max(1,Math.round(t)));
if(rtts.length<10)throw Error("请求样本太少");
async function replay(offset,rotation){
  let now=0, next=offset, awaiting=null, cursor=0, count=0, last=offset, ack=null;
  const ctx={state:'running',destination:{},currentTime:0,
    getOutputTimestamp(){return {contextTime:this.currentTime-.015,performanceTime:now-15}},
    createBuffer(_c,n,hz){return {duration:n/hz,getChannelData(){return new Float32Array(n)}}},
    createBufferSource(){return {connect(){},disconnect(){},stop(){},start(t){this.until=t+this.buffer.duration}}}};
  const a=new TrialAudio(ctx,()=>now);
  for(let t=0;t<1800;t++){
    now=t+1000;ctx.currentTime=now/1000;
    for(const n of [...a.nodes])if(n.until<=ctx.currentTime)n.onended?.();
    if(awaiting&&t===awaiting.end){
      const {start,mid}=awaiting;
      last=t;
      while(cursor<packets.length&&dt(packets[cursor].sent_ns)<=mid){
        const row=packets[cursor++];
        a.packet({...row,ttl_ms:Math.floor(dt(row.due_ns)-mid)},start+1000);
        if(a.cancelled) return 'packet_or_queue';
      }
      ack=await a.receipt();awaiting=null;
    }
    if(t===next){
      next+=25;a.pump();
      if(t-last>140)return 'no_reply';
      if(a.cancelled||(a.nodes.size&&now>=a.liveUntil))return 'expired';
      if(!awaiting){
        if(ack && a.receiptFresh() && ack.bytes===48480&&ack.sha256===STOP_SHA) return 'ack';
        const delay=rtts[(rotation+count++)%rtts.length];
        awaiting={start:t,mid:t+delay/2,end:t+delay};
      }
    }
  }
  return 'incomplete';
}
(async()=>{
  const tally={};for(let k=0;k<25;k++){
    const v=await replay(k,k%rtts.length);tally[v]=(tally[v]||0)+1;
  }
  console.log(JSON.stringify({simulated:true,protocol:timings.proto,device_lag_assumed_ms:15,real_device:false,real_audio:false,version_sha256:cryptoNode.createHash('sha256').update(fs.readFileSync(path.join(dir,'app.js'))).digest('hex'),cases:25,synthetic_results:tally}));
})().catch(e=>{console.error(e);process.exitCode=1;});
