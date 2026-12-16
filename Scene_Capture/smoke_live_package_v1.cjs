// 独立解包后只检查静态文件页面；禁用GPU并阻断HTTP(S)。
const {chromium}=require('C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const path=require('path');
const fs=require('fs');
const {pathToFileURL}=require('url');
const base=__dirname;
const unpack=path.join(base,'evidence/package_smoke_live/Scene_Capture');
const file=(...parts)=>pathToFileURL(path.join(unpack,...parts)).href;
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-gpu','--disable-software-rasterizer']});
 const page=await browser.newPage({viewport:{width:1280,height:900}});
 const errors=[],blocked=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/*',r=>/^https?:/.test(r.request().url())?(blocked.push(r.request().url()),r.abort()):r.continue());
 await page.goto(file('evidence/live_update_v1/smoke_recomputed/查看结果.html'));
 const fixtureViews=await page.locator('#pick option').count();
 for(let i=0;i<fixtureViews;i++){
   await page.locator('#pick').selectOption({index:i});
   const good=await page.locator('.grid img').evaluateAll(async a=>{await Promise.all(a.map(x=>x.decode()));return a.every(x=>x.naturalWidth>0)});
   if(!good)throw Error('夹具视角缺图 '+i);
 }
 await page.screenshot({path:path.join(base,'evidence/live_package_fixture_v1.png'),fullPage:true});
 await page.goto(file('evidence/live_update_v1/pose165408_frozen/查看结果.html'));
 const poseViews=await page.locator('#pick option').count();
 for(let i=0;i<poseViews;i++){
   await page.locator('#pick').selectOption({index:i});
   const good=await page.locator('.grid img').evaluateAll(async a=>{await Promise.all(a.map(x=>x.decode()));return a.every(x=>x.naturalWidth>0)});
   if(!good)throw Error('位姿视角缺图 '+i);
 }
 await page.screenshot({path:path.join(base,'evidence/live_package_pose_frozen_v1.png'),fullPage:true});
 const result={schema:'scene-live-package-smoke.v1',fixture_views:fixtureViews,pose_views:poseViews,
   errors,blocked_http_requests:blocked,offline:true,gpu_disabled:true,
   source_root:unpack,fixture_recomputed:true,pose_verification_mode:'frozen_producer_bundle'};
 fs.writeFileSync(path.join(base,'evidence/live_package_smoke_v1.json'),JSON.stringify(result,null,2));
 console.log(JSON.stringify(result));
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
