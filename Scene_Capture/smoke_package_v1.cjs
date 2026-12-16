// 只从独立解压目录加载静态页；浏览器禁用GPU并拦截所有HTTP请求。
const {chromium}=require('C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs');
const path=require('path');
const {pathToFileURL}=require('url');
const base=__dirname;
const unpack=path.join(base,'evidence','package_smoke','Scene_Capture');
const evidence=path.join(base,'evidence');
const file=(...parts)=>pathToFileURL(path.join(unpack,...parts)).href;
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-gpu','--disable-software-rasterizer']});
 const page=await browser.newPage({viewport:{width:1280,height:900}});
 const errors=[],blocked=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/*',r=>/^https?:/.test(r.request().url())?(blocked.push(r.request().url()),r.abort()):r.continue());
 await page.goto(file('evidence','surface_v1','查看结果.html'));
 const options=await page.locator('#pick option').count();
 const results=[];
 for(let n=0;n<options;n++){
   await page.locator('#pick').selectOption({index:n});
   const loaded=await page.locator('.grid img').evaluateAll(async images=>{await Promise.all(images.map(i=>i.decode()));return images.every(i=>i.naturalWidth>0)});
   if(!loaded)throw Error('三态视角图缺失 '+n);
   results.push(await page.locator('#pick').inputValue());
 }
 await page.locator('#unknown').uncheck();
 if(await page.locator('#unknownimg').evaluate(i=>getComputedStyle(i).display)!=='none')throw Error('未知层关闭失败');
 await page.locator('#unknown').check();
 if(await page.locator('#unknownimg').evaluate(i=>getComputedStyle(i).display)==='none')throw Error('未知层开启失败');
 await page.screenshot({path:path.join(evidence,'package_smoke_surface_v1.png'),fullPage:true});
 await page.goto(file('captures','20261109_165408','comparison','查看结果.html'));
 const buttons=await page.locator('nav button').count();
 for(let n=0;n<buttons;n++){
   await page.locator('nav button').nth(n).click();
   await page.locator('#view').evaluate(i=>i.decode());
   if(await page.locator('#view').evaluate(i=>i.naturalWidth)===0)throw Error('点云高斯视角缺失 '+n);
 }
 const video=await page.locator('video').first().evaluate(async v=>{if(v.readyState<1)await new Promise((resolve,reject)=>{v.addEventListener('loadedmetadata',resolve,{once:true});v.addEventListener('error',reject,{once:true})});return {duration:v.duration,readyState:v.readyState}});
 if(!(video.duration>=4.5&&video.duration<=5.5))throw Error('五秒视频未加载');
 for(const name of ['reconstruction/depth_fused.ply','reconstruction/fit/export_2100.ply']){
   if(fs.statSync(path.join(unpack,'captures','20261109_165408',name)).size<1000000)throw Error('模型文件缺失 '+name);
 }
 await page.screenshot({path:path.join(evidence,'package_smoke_models_v1.png'),fullPage:true});
 const report={offline_http_blocked:true,views:results,unknown_toggle:true,comparison_views:buttons,video,errors,blocked,source_root:unpack};
 fs.writeFileSync(path.join(evidence,'package_smoke_v1.json'),JSON.stringify(report,null,2));
 console.log(JSON.stringify(report));
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
