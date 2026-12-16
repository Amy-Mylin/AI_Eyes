const fs=require('fs');
const http=require('http'),zlib=require('zlib');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const base='http://127.0.0.1:34729/scan_product';
 const read=url=>new Promise((resolve,reject)=>http.get(url,r=>{
  const chunks=[];r.on('data',d=>chunks.push(d));r.on('error',reject);r.on('end',()=>{
   const bytes=Buffer.concat(chunks);resolve(r.headers['content-encoding']==='gzip'?zlib.gunzipSync(bytes):bytes);
  });
 }).on('error',reject));
 const native=JSON.parse(await read(base+'/model-state'));
 const precise=JSON.parse(await read(base+'/refined-state'));
 const nativeBytes=await read(base+'/model?rev='+native.revision);
 const preciseBytes=await read(base+'/model?rev='+precise.revision);
 const duration=Number(process.argv[2]||7200)*1000;
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 const results={scenario:'反复加载两份已保存真实高斯模型的浏览器稳定性试验',duration_s:duration/1000,errors:[],samples:[]};
 const file='Scene_Capture/evidence/scan_upgrade_20261113/gpu_soak.json';
 try{
  const p=await b.newPage({viewport:{width:1280,height:800}});
  p.on('pageerror',e=>results.errors.push(String(e)));
  let generation=1;
  await p.route('**/model-state',r=>r.fulfill({json:{...(generation%2?native:precise),revision:String(generation)}}));
  await p.route('**/model?rev=*',r=>{
   const revision=Number(new URL(r.request().url()).searchParams.get('rev'));
   return r.fulfill({contentType:'application/octet-stream',body:revision%2?nativeBytes:preciseBytes});
  });
  await p.goto(base+'/viewer');
  const start=Date.now();
  await p.waitForFunction(()=>room.revision==='1',null,{timeout:120000});
  await p.evaluate(()=>{
   window.intervals=[];let prior=performance.now();
   function monitor(now){intervals.push(now-prior);prior=now;requestAnimationFrame(monitor)}requestAnimationFrame(monitor);
  });
  await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/product_native.png'});
  while(Date.now()-start<duration){
   generation++;
   await p.waitForFunction(r=>room.revision===r,String(generation),{timeout:120000});
   await p.evaluate(()=>{
    const {camera,controls}=room;
    camera.position.x=.15*Math.sin(performance.now()/30000);
    controls.update();
   });
   const sample=await p.evaluate(()=>{
    const values=intervals.splice(0).filter(v=>v>0).sort((a,b)=>a-b);
    return {points:room.viewer.splatMesh.geometry.instanceCount,heap:performance.memory?.usedJSHeapSize,
     median_ms:values[Math.floor(values.length*.5)],p95_ms:values[Math.floor(values.length*.95)],geometries:room.renderer.info.memory.geometries,textures:room.renderer.info.memory.textures};
   });
   results.samples.push({elapsed_s:(Date.now()-start)/1000,generation,...sample});
   fs.writeFileSync(file,JSON.stringify(results,null,2));
   if(generation===2)await p.screenshot({path:'Scene_Capture/evidence/scan_upgrade_20261113/product_refined.png'});
   await p.waitForTimeout(9000);
  }
  results.completed=true;fs.writeFileSync(file,JSON.stringify(results,null,2));console.log('completed',results.samples.length,results.errors.length);
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
