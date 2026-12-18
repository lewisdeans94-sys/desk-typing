// "A tap happened now" detectors. Each is fed a stream of levels (microphone peak, phone shake)
// and fires when a level jumps well above its recent background.

export interface SpikeOptions {
  /** Fire when the level exceeds the background by this factor. */
  ratio: number;
  /** Never fire below this level, however quiet the background. */
  floor: number;
  /** Ignore further spikes for this long after firing (ms). */
  refractoryMs: number;
}

export class SpikeDetector {
  /** Running estimate of the level when nothing is happening. */
  background = 0;
  private lastFire = -Infinity;

  constructor(public options: SpikeOptions) {}

  /** Feed one level reading. Returns true if this reading is the start of a spike. */
  push(level: number, timeMs: number): boolean {
    const { ratio, floor, refractoryMs } = this.options;
    const threshold = Math.max(floor, this.background * ratio);
    const quiet = timeMs - this.lastFire >= refractoryMs;
    if (level > threshold && quiet) {
      this.lastFire = timeMs;
      return true;
    }
    // Learn the background only from readings that are not part of a spike, so a burst of
    // typing does not raise the bar against itself.
    if (level <= threshold) this.background += (level - this.background) * 0.05;
    return false;
  }
}

/** Peak absolute value of the newest `count` samples. */
export function recentPeak(samples: Float32Array, count: number): number {
  let peak = 0;
  for (let i = Math.max(0, samples.length - count); i < samples.length; i++) {
    const v = Math.abs(samples[i]!);
    if (v > peak) peak = v;
  }
  return peak;
}
