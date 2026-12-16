const fs=require('fs'),path=require('path');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 try{
 const raw=JSON.parse(fs.readFileSync('target/rejoin_1794576251478/rejoin_1794576251478_detail/eval.json'));
 const cal=JSON.parse(fs.readFileSync('Moxing/gaosipomo_lab/教室采集_20261113_205758/calibration.json')).color;
 const previous=JSON.parse(fs.readFileSync('Moxing/gaosipomo_lab/教室采集_20261113_205758/清晰度与回接/回接核验.json')).accepted;
 const recent=JSON.parse(fs.readFileSync('Moxing/gaosipomo_lab/教室采集_20261113_205758/清晰度与回接/实时程序回放分段关系.json')).links;
 for(const model of process.argv.slice(2)){
  const p=await b.newPage({viewport:{width:640,height:480}});
  await p.route('**/viewer.js',r=>r.fulfill({contentType:'text/javascript',body:fs.readFileSync('Scene_Capture/assets/room_viewer.bundle.js')}));
  await p.route('**/model-state',r=>r.fulfill({json:{revision:'1234',root:2,epoch:2,gaussians:1,observed_ms:0}}));
  await p.route('**/model?rev=*',r=>r.fulfill({contentType:'application/octet-stream',body:fs.readFileSync(model)}));
  await p.goto('http://127.0.0.1:34727/room_upgrade/viewer');
  await p.addStyleTag({content:'header{display:none}canvas{width:640px!important;height:480px!important}'});
  await p.evaluate(()=>dispatchEvent(new Event('resize')));
  await p.waitForFunction(()=>window.room?.viewer.splatMesh.geometry.instanceCount>0,null,{timeout:120000});
  const stem=path.basename(model,'.ply');const dest=path.join('Scene_Capture/evidence/scan_upgrade_20261113',stem);fs.mkdirSync(dest,{recursive:true});
  const graphFile='Scene_Capture/evidence/scan_upgrade_20261113/pose_graph/query_poses.json';
  const graphPoses=model.includes('pose_graph')?JSON.parse(fs.readFileSync(graphFile)):{};
  for(const [n,inputPose] of raw.views){
   const T=graphPoses[String(n)]?.optimized||inputPose;
   await p.evaluate(({T,cal})=>{
    const {camera:c,controls:ctl}=room;const C=T.map(row=>row[3]).slice(0,3);c.position.set(...C);c.up.set(-T[0][1],-T[1][1],-T[2][1]);
    ctl.target.set(C[0]+T[0][2],C[1]+T[1][2],C[2]+T[2][2]);ctl.update();
    const near=.015,far=80,w=640,h=480;
    c.projectionMatrix.set(2*cal.fx/w,0,1-2*(cal.ppx+.5)/w,0,0,2*cal.fy/h,2*(cal.ppy+.5)/h-1,0,0,0,-(far+near)/(far-near),-2*far*near/(far-near),0,0,-1,0);c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
   },{T,cal});
   await p.waitForTimeout(500);
   const data=await p.evaluate(()=>document.querySelector('canvas').toDataURL('image/png').split(',')[1]);fs.writeFileSync(path.join(dest,n+'.png'),Buffer.from(data,'base64'));
  }
  console.log(stem,await p.evaluate(()=>room.viewer.splatMesh.geometry.instanceCount));await p.close();
 }
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
