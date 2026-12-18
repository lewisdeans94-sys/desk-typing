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

export interface OnsetOptions {
  /** Fire when the level is this many times the level just before it (a sudden rise). */
  rise: number;
  /** …and this many times the room's quiet level. Lower is more sensitive. */
  quietRatio: number;
  /** Never fire below this level. */
  floor: number;
  refractoryMs: number;
}

/**
 * Hears taps as sudden rises in sound. Tuned on a recording of real desk typing: a fingertip on a
 * desk is a soft thud that jumps up within a few milliseconds and rings for about a tenth of a
 * second, so the next tap often lands on the tail of the last one. Comparing against the level
 * just before (not a slow average) catches those, and the room's quiet level is taken as a low
 * percentile of the last couple of seconds so a burst of typing cannot raise it.
 */
export class OnsetDetector {
  private recent: number[] = [];
  private quiet = 0;
  private sinceQuiet = 0;
  private lastFire = -Infinity;
  /** The level a reading had to beat last time; for the sensitivity meter. */
  threshold = 0;

  constructor(public options: OnsetOptions) {}

  /** Feed one level reading (about every 5 ms). Returns true at the start of a tap. */
  push(level: number, timeMs: number): boolean {
    const { rise, quietRatio, floor, refractoryMs } = this.options;
    const n = this.recent.length;
    let fire = false;
    if (n >= 8) {
      const before = this.recent.slice(n - 6, n - 1).sort((a, b) => a - b)[2]!; // median of 5
      this.threshold = Math.max(floor, this.quiet * quietRatio, before * rise);
      fire = level > this.threshold && timeMs - this.lastFire >= refractoryMs;
      if (fire) this.lastFire = timeMs;
    }
    this.recent.push(level);
    if (this.recent.length > 400) this.recent.shift();
    if (++this.sinceQuiet >= 16 || n < 8) {
      this.sinceQuiet = 0;
      const sorted = [...this.recent].sort((a, b) => a - b);
      this.quiet = sorted[Math.floor(sorted.length * 0.2)] ?? 0;
    }
    return fire;
  }
}
