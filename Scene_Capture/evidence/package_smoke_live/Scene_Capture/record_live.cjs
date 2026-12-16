const {chromium}=require('C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs');
const path=require('path');
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:false,args:['--use-angle=d3d11','--force_high_performance_gpu','--window-size=1440,900']});
 const p=await b.newPage({viewport:{width:1280,height:720}});
 p.on('pageerror',e=>console.log(String(e)));
 await p.goto('http://127.0.0.1:8770/Scene_Capture/live_update.html');
 await p.waitForFunction(()=>window.liveFrames>0,{},{timeout:20000});
 const folder=JSON.parse(fs.readFileSync(path.join(__dirname,'active_dynamic.json'),'utf8')).folder;
 const recording=p.evaluate(()=>window.startRecording());
 await p.screenshot({path:folder+'/screen_start.png'});
 console.log('LIVE page and recording started '+folder);
 const data=await recording;
 fs.writeFileSync(folder+'/live_update.webm',Buffer.from(data,'base64'));
 await p.screenshot({path:folder+'/screen_end.png'});
 console.log(JSON.stringify(await p.evaluate(()=>({frames:window.liveFrames,status:window.lastStatus}))));
 await b.close();
})().catch(e=>{console.error(e);process.exit(1)});
