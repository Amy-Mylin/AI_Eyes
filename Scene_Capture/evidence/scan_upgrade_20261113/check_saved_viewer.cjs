const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 try{
  const p=await b.newPage({viewport:{width:1280,height:800}}),errors=[];
  p.on('pageerror',e=>errors.push(String(e)));
  await p.route(/^https?:/,r=>r.abort());
  await p.goto(pathToFileURL(path.resolve('Scene_Capture/captures/room_20261114_085022_20261114_085150_4a89b2fa/教室精修模型.html')).href);
  await p.waitForFunction(()=>window.room?.viewer.splatMesh.geometry.instanceCount>0,null,{timeout:90000});
  await p.waitForTimeout(500);await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/最终精修模型.png'});
  const a=await p.evaluate(()=>room.camera.position.toArray());
  await p.locator('#overview').click();await p.waitForTimeout(350);
  const result=await p.evaluate(()=>({points:room.viewer.splatMesh.geometry.instanceCount,position:room.camera.position.toArray()}));
  if(errors.length||a.join()===result.position.join())throw Error(JSON.stringify(errors));
  fs.writeFileSync('Scene_Capture/evidence/scan_upgrade_20261113/final_saved_viewer.json',JSON.stringify({errors,front:a,overview:result},null,2));console.log(result.points);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
