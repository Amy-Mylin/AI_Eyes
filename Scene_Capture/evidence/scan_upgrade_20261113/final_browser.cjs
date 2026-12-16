const fs=require('fs');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 try{
  const p=await b.newPage({viewport:{width:1280,height:800}});
  const errors=[];p.on('pageerror',e=>errors.push(String(e)));
  const base='http://127.0.0.1:34726/room_1794393062230';
  await p.goto(base);
  await p.waitForSelector('#refine');
  await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/最终采集入口.png'});
  await p.goto(base+'/viewer');
  await p.waitForFunction(()=>window.room?.viewer.splatMesh.geometry.instanceCount>0,null,{timeout:90000});
  const before=await p.evaluate(()=>room.camera.position.toArray());
  await p.evaluate(()=>{room.camera.position.x+=.3;room.controls.update()});
  await p.waitForTimeout(800);
  const after=await p.evaluate(()=>({position:room.camera.position.toArray(),points:room.viewer.splatMesh.geometry.instanceCount,revision:room.revision,status:document.querySelector('#status').textContent}));
  await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/最终实时模型.png'});
  if(errors.length||before[0]===after.position[0])throw Error(JSON.stringify(errors));
  fs.writeFileSync('Scene_Capture/evidence/scan_upgrade_20261113/final_browser.json',JSON.stringify({before,after,errors},null,2));
  console.log(after.points,after.revision);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
