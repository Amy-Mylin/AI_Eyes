const fs=require('fs'),path=require('path');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const w='Scene_Capture/evidence/lit_scan_20261114',views=JSON.parse(fs.readFileSync(w+'/quality/views.json')),k=JSON.parse(fs.readFileSync(w+'/quality/calibration.json')).color;
 const refined=JSON.parse(fs.readFileSync(w+'/capture.json')).folder;
 const model='Scene_Capture/captures/'+refined+'/refined/1794622277555617585/fit/export_4000.ply';
 const browser=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:['--use-angle=d3d11']});
 try{
 for(const [name,file] of [['native',w+'/native.ply'],['refined',model]]){
 const p=await browser.newPage({viewport:{width:1280,height:720}});
 await p.route('**/model-state',r=>r.fulfill({json:{revision:'1',root:1,format:'ply',gaussians:1,observed_ms:0}}));
 await p.route('**/model?rev=*',r=>r.fulfill({contentType:'application/octet-stream',body:fs.readFileSync(file)}));
 await p.goto('http://127.0.0.1:34726/room_1794393062230/viewer');
 await p.addStyleTag({content:'header{display:none}canvas{width:1280px!important;height:720px!important}'});
 await p.evaluate(()=>dispatchEvent(new Event('resize')));
 await p.waitForFunction(()=>window.room?.revision==='1',null,{timeout:90000});
 for(const view of views){
 await p.evaluate(async({T,k})=>{
 const {camera:c,controls:ctl,viewer}=room;
 c.position.set(T[0][3],T[1][3],T[2][3]);c.up.set(-T[0][1],-T[1][1],-T[2][1]);
 ctl.target.set(T[0][3]+T[0][2],T[1][3]+T[1][2],T[2][3]+T[2][2]);ctl.update();
 const near=.015,far=80;c.projectionMatrix.set(2*k.fx/1280,0,1-2*(k.ppx+.5)/1280,0,0,2*k.fy/720,2*(k.ppy+.5)/720-1,0,0,0,-(far+near)/(far-near),-2*far*near/(far-near),0,0,-1,0);c.projectionMatrixInverse.copy(c.projectionMatrix).invert();c.updateMatrixWorld(true);await viewer.runSplatSort(true);
 },{T:view.T,k});
 await p.waitForTimeout(300);
 const data=await p.evaluate(()=>document.querySelector('canvas').toDataURL('image/png').split(',')[1]);fs.writeFileSync(w+'/quality/'+name+'-'+view.number+'.png',Buffer.from(data,'base64'));
 }
 await p.close();
 }
 }finally{await browser.close();}
 console.log('three native and refined heldout views rendered');
})().catch(e=>{console.error(e);process.exitCode=1});
