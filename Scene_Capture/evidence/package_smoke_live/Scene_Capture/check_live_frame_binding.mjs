import {sameFrame} from './live_frame_binding.mjs';
import fs from 'node:fs';
const headers=(v,e,f)=>({get:k=>({'X-Version':String(v),'X-Epoch':String(e),'X-Source-Frame':String(f)})[k]});
const status={version:5,epoch:2,frame_id:100};
const good=Array.from({length:4},()=>({ok:true,headers:headers(5,2,100)}));
if(!sameFrame(status,good))throw Error('同帧被拒绝');
for(const field of ['version','epoch','frame']){
 const mix=good.slice();mix[2]={ok:true,headers:headers(field==='version'?6:5,field==='epoch'?3:2,field==='frame'?101:100)};
 if(sameFrame(status,mix))throw Error('混源被接受 '+field);
}
const disconnected=good.slice();disconnected[3]={ok:false,headers:headers(5,2,100)};
if(sameFrame(status,disconnected))throw Error('断连被接受');
const report={schema:'scene-frame-binding-check.v1',same_frame:'pass',mixed_version_epoch_frame:'rejected',disconnect:'rejected',scope:'pure JS response contract; no GPU'};
fs.writeFileSync(new URL('./evidence/live_update_v1/frame_binding_check.json',import.meta.url),JSON.stringify(report,null,2));
console.log(JSON.stringify(report));
