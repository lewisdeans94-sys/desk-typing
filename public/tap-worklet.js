// Runs on the audio thread, so it hears every sample even while the page is busy tracking hands.
// Reports the loudest sample of each ~5 ms slice, stamped with the audio clock.
class TapMeter extends AudioWorkletProcessor {
  constructor() {
    super();
    this.peak = 0;
    this.blocks = 0;
    this.start = 0;
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (this.blocks === 0) this.start = currentTime;
    if (channel) {
      for (let i = 0; i < channel.length; i++) {
        const v = Math.abs(channel[i]);
        if (v > this.peak) this.peak = v;
      }
    }
    if (++this.blocks >= 2) {
      this.port.postMessage([this.start, this.peak]);
      this.peak = 0;
      this.blocks = 0;
    }
    return true;
  }
}
registerProcessor('tap-meter', TapMeter);
