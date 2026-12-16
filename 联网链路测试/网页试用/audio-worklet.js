// 只输出16kHz、单声道、16bit输入；不把麦克风声音送往扬声器。
class MicrophonePcm extends AudioWorkletProcessor {
  constructor(){super();this.phase=0;this.sum=0;this.count=0;this.buffer=new Int16Array(1600);this.pos=0;}
  process(inputs){
    const channel=inputs[0]?.[0];if(!channel)return true;
    for(const value of channel){
      this.sum+=value;this.count++;this.phase+=16000/sampleRate;
      if(this.phase>=1){
        this.phase-=1;const sample=Math.max(-1,Math.min(1,this.sum/this.count));
        this.buffer[this.pos++]=Math.round(sample*(sample<0?32768:32767));this.sum=0;this.count=0;
        if(this.pos===1600){this.port.postMessage(this.buffer.buffer,[this.buffer.buffer]);this.buffer=new Int16Array(1600);this.pos=0;}
      }
    }
    return true;
  }
}
registerProcessor('microphone-pcm',MicrophonePcm);
