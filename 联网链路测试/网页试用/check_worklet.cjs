// 单独核查重采样算法，不启动浏览器或任何设备。
const fs=require('fs'),vm=require('vm'),assert=require('assert');
let Processor;
const chunks=[];
const context={sampleRate:48000,AudioWorkletProcessor:class{constructor(){this.port={postMessage:b=>chunks.push(new Int16Array(b).slice())};}},registerProcessor:(_,p)=>{Processor=p;}};
vm.createContext(context);vm.runInContext(fs.readFileSync(__dirname+'/audio-worklet.js','utf8'),context);
const processor=new Processor();
for(let i=0;i<48000;i+=128){const a=new Float32Array(Math.min(128,48000-i));for(let j=0;j<a.length;j++)a[j]=.5*Math.sin(2*Math.PI*440*(i+j)/48000);processor.process([[a]]);}
assert.strictEqual(chunks.length,10);assert.strictEqual(chunks.reduce((n,c)=>n+c.length,0),16000);
assert(chunks[0].some(x=>Math.abs(x)>10000));console.log('48kHz→16kHz, 1秒输入→16000采样，100ms分块通过');
