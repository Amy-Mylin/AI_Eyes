class ComputerAudio {
  constructor(onInput, onPlayed, onError) {
    this.onInput = onInput;
    this.onPlayed = onPlayed;
    this.onError = onError;
    this.sources = new Set();
  }

  async open() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext)
      throw Error('请用 Edge 或 Chrome 打开桌面 CMD 启动的本地页面。');
    this.context = new AudioContext({latencyHint:'interactive'});
    await this.context.resume();
    if (this.closed) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      video:false, audio:{channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true}
    });
    if (this.closed) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    this.stream = stream;
    for (const track of stream.getAudioTracks()) {
      track.addEventListener('ended', () => {
        if (!this.closed) this.onError('电脑麦克风已断开，请检查 Windows 的输入设备。');
      });
    }
    await this.context.audioWorklet.addModule('/audio-worklet.js');
    if (this.closed) return;
    this.mic = new AudioWorkletNode(this.context,'microphone-pcm');
    this.input = this.context.createMediaStreamSource(stream);
    const silent = this.context.createGain();
    silent.gain.value = 0;
    this.input.connect(this.mic);
    this.mic.connect(silent).connect(this.context.destination);
    this.mic.port.onmessage = ({data}) => this.onInput(data);
    this.mic.onprocessorerror = () => this.onError('电脑收音中断，请重新开始。');
  }

  begin(serial) {
    if (this.closed) return;
    this.cancel();
    this.serial = serial;
    this.received = 0;
    this.playAt = 0;
    this.finished = false;
  }

  play(raw) {
    if (!this.serial || this.finished || this.closed || !raw.byteLength || raw.byteLength % 2) return;
    const pcm = new DataView(raw);
    const buffer = this.context.createBuffer(1,raw.byteLength/2,24000);
    const samples = buffer.getChannelData(0);
    for (let i=0; i<samples.length; i++) samples[i] = pcm.getInt16(i*2,true)/32768;
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const serial = this.serial;
    this.sources.add(source);
    source.onended = () => {
      this.sources.delete(source);
      source.disconnect();
      if (serial===this.serial) this.acknowledge();
    };
    const now = this.context.currentTime;
    const start = this.playAt > now ? this.playAt : now+.09;
    source.start(start);
    this.playAt = start + buffer.duration;
    this.received += raw.byteLength;
  }

  finish(serial) {
    if (this.serial === serial) {
      this.finished = true;
      this.acknowledge();
    }
  }

  acknowledge() {
    if (this.serial && this.finished && this.sources.size === 0) {
      this.onPlayed(this.serial,this.received);
      this.serial = null;
    }
  }

  cancel(serial) {
    if (serial != null && serial !== this.serial) return;
    this.serial = null;
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    this.sources.clear();
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.cancel();
    this.mic?.disconnect();
    this.input?.disconnect();
    this.stream?.getTracks().forEach(track => track.stop());
    if (this.context?.state !== 'closed') this.context?.close().catch(() => {});
  }
}
