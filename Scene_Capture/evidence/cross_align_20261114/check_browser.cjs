const fs=require('fs');
const {chromium}=require("C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");
(async()=>{
 const browser=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--use-angle=d3d11"]});
 const base="http://127.0.0.1:34726/room_1794393062230",results=[];
 try{
 const page=await browser.newPage({viewport:{width:1280,height:800}}),errors=[];
 page.on("pageerror",e=>errors.push(String(e)));
 await page.goto(base+"/viewer?region=group-1");
 for(const key of ["group-1","epoch-9","group-2","refined"]){
  await page.waitForSelector('#region');
  await page.selectOption('#region',key);
  const endpoint=key==='refined'?'/refined-state':'/coverage-model?key='+key;
  const expected=await(await page.request.get(base+endpoint)).json();
  await page.waitForFunction(revision=>window.room?.revision===revision,String(expected.revision),{timeout:90000});
  await page.waitForTimeout(300);
  const before=await page.evaluate(()=>room.camera.position.toArray());
  await page.screenshot({path:'Scene_Capture/evidence/cross_align_20261114/view-'+key+'.png'});
  await page.mouse.move(550,400);await page.mouse.down();await page.mouse.move(650,410,{steps:6});await page.mouse.up();
  const after=await page.evaluate(()=>room.camera.position.toArray());
  if(before.join()===after.join())throw Error('controls failed '+key);
  results.push({key,gaussians:expected.gaussians,root:expected.root});
 }
 if(errors.length)throw Error(JSON.stringify(errors));
 fs.writeFileSync('Scene_Capture/evidence/cross_align_20261114/browser.json',JSON.stringify({results,errors},null,2));
 console.log(results);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
