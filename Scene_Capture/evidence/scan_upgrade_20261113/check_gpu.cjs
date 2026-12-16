const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
const fs=require("fs");
(async()=>{
 const browser=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 try{
 const page=await browser.newPage({viewport:{width:1280,height:820}});
 const errors=[];const modelResponses=[];
 page.on("pageerror",e=>errors.push(String(e)));
 page.on("response",r=>{if(r.url().includes("/model?rev="))modelResponses.push(r.status());});
 await page.goto("http://127.0.0.1:34727/room_upgrade/viewer");
 await page.waitForFunction(()=>window.room?.viewer.splatMesh.geometry.instanceCount>0,null,{timeout:120000});
 const old=await page.evaluate(()=>({points:room.viewer.splatMesh.geometry.instanceCount,position:room.camera.position.toArray()}));
 await page.screenshot({path:"Scene_Capture/evidence/scan_upgrade_20261113/free_view_gpu.png"});
 await page.evaluate(()=>{room.camera.position.x+=.4;room.controls.update();});
 await page.waitForTimeout(500);
 const current=await page.evaluate(()=>({points:room.viewer.splatMesh.geometry.instanceCount,position:room.camera.position.toArray(),status:document.querySelector("#status").textContent}));
 fs.writeFileSync("Scene_Capture/evidence/scan_upgrade_20261113/viewer_browser.json",JSON.stringify({old,current,errors,modelResponses},null,2));
 if(errors.length||!modelResponses.includes(200))throw Error(JSON.stringify({errors,modelResponses}));
 console.log(old.points,current.position);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
