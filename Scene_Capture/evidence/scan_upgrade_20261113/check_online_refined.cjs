const fs=require('fs');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 try{
 const p=await b.newPage({viewport:{width:1280,height:800}}),errors=[];p.on('pageerror',e=>errors.push(String(e)));
 await p.goto('http://127.0.0.1:34726/room_1794393062230/viewer?quality=refined');
 await p.waitForFunction(()=>!!window.room?.revision,null,{timeout:90000});
 await p.waitForTimeout(500);
 await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/最终在线精修模型.png'});
 const before=await p.evaluate(()=>room.camera.position.toArray());
 await p.mouse.move(620,420);await p.mouse.down();await p.mouse.move(800,450,{steps:12});await p.mouse.up();
 await p.mouse.wheel(0,-180);await p.waitForTimeout(400);
 const result=await p.evaluate(()=>({revision:room.revision,points:room.viewer.splatMesh.geometry.instanceCount,status:document.querySelector('#status').textContent}));
 const after=await p.evaluate(()=>room.camera.position.toArray());
 if(before.join()===after.join())throw Error('mouse controls did not move camera');
 fs.writeFileSync('Scene_Capture/evidence/scan_upgrade_20261113/final_online_refined.json',JSON.stringify({result,errors,before,after},null,2));
 if(errors.length)throw Error(errors.join());console.log(result.points);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
