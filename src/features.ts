// Model inputs: what both hands looked like in the pictures around a tap. This mirrors
// tools/features.py number for number; a test checks the two against a shared fixture.

export interface Landmark {
  x: number;
  y: number;
  z: number;
}
export type Hand = readonly Landmark[];

const TIPS = [4, 8, 12, 16, 20] as const;
const PALM = [0, 5, 9, 13, 17] as const;
/** Pictures sampled around each tap (ms from the tap). */
export const OFFSETS = [-66, -33, 0, 33, 66, 100] as const;
const LOOKBACK = 3;
const HOME_WINDOW_MS = 20000;
const HOME_MIN = 15;
export const PER_HAND = 88;
export const FEATURE_COUNT = OFFSETS.length * 2 * PER_HAND;
/** How long after a tap the last sampled picture is (ms): wait this long before deciding. */
export const LAST_OFFSET_MS = OFFSETS[OFFSETS.length - 1]!;

type Side = 'L' | 'R';
interface Seen {
  t: number;
  L?: Hand;
  R?: Hand;
}

const span = (h: Hand): number => Math.hypot(h[0]!.x - h[9]!.x, h[0]!.y - h[9]!.y);

function palmOf(h: Hand): [number, number] {
  let x = 0;
  let y = 0;
  for (const i of PALM) {
    x += h[i]!.x;
    y += h[i]!.y;
  }
  return [x / PALM.length, y / PALM.length];
}

/**
 * Which hand is which, by where it is: 'L' is the hand on the picture's right half (the typist's
 * left when the camera faces them). Two hands on one side: keep the larger, the other is a ghost.
 */
export function handsBySide(hands: readonly Hand[]): { L?: Hand; R?: Hand } {
  const out: { L?: Hand; R?: Hand } = {};
  for (const h of hands) {
    const side: Side = palmOf(h)[0] > 0.5 ? 'L' : 'R';
    const have = out[side];
    if (have && span(h) < span(have)) continue;
    out[side] = h;
  }
  return out;
}

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  const mid = values.length >> 1;
  return values.length % 2 ? values[mid]! : (values[mid - 1]! + values[mid]!) / 2;
}

/** Palm centre (2), hand size (1) and five fingertips (10) of one hand in one picture. */
function restRow(h: Hand): number[] {
  const row = [...palmOf(h), span(h)];
  for (const t of TIPS) row.push(h[t]!.x, h[t]!.y);
  return row;
}

/** Remembers recent pictures and turns the ones around a tap into the model's inputs. */
export class FeatureTracker {
  private seen: Seen[] = [];

  /** Add a picture's hands. `t` must be on the same clock as tap times. */
  push(t: number, hands: readonly Hand[]): void {
    this.seen.push({ t, ...handsBySide(hands) });
    // Keep the resting-place window plus the pictures a pending tap may still need.
    while (this.seen.length && this.seen[0]!.t < t - HOME_WINDOW_MS - 2000) this.seen.shift();
  }

  get newest(): number {
    return this.seen.length ? this.seen[this.seen.length - 1]!.t : -Infinity;
  }

  /** Where a hand has been resting: its median over the window ending at picture `i`. */
  home(side: Side, i: number): number[] | null {
    const end = this.seen[i]!.t;
    const rows: number[][] = [];
    for (let j = i; j >= 0 && end - this.seen[j]!.t <= HOME_WINDOW_MS; j--) {
      const h = this.seen[j]![side];
      if (h) rows.push(restRow(h));
    }
    if (rows.length < HOME_MIN) return null;
    return Array.from({ length: 13 }, (_, c) => median(rows.map((r) => r[c]!)));
  }

  /** The model's inputs for a tap at `tapTime`. Missing hands leave NaN, which the model fills in. */
  features(tapTime: number): Float64Array {
    const out = new Float64Array(FEATURE_COUNT).fill(NaN);
    if (!this.seen.length) return out;
    let at = 0;
    for (const d of OFFSETS) {
      let i = 0;
      let bestGap = Infinity;
      this.seen.forEach((f, k) => {
        const gap = Math.abs(f.t - (tapTime + d));
        if (gap < bestGap) {
          bestGap = gap;
          i = k;
        }
      });
      const before = this.seen[Math.max(0, i - LOOKBACK)]!;
      for (const side of ['L', 'R'] as const) {
        const hand = this.seen[i]![side];
        const home = hand ? this.home(side, i) : null;
        if (hand && home) this.fill(out, at, hand, before[side], home);
        at += PER_HAND;
      }
    }
    return out;
  }

  private fill(out: Float64Array, at: number, hand: Hand, before: Hand | undefined, home: number[]): void {
    const S = home[2]!;
    const [px, py] = palmOf(hand);
    const size = span(hand) + 1e-6;
    let k = at;
    out[k++] = (px - home[0]!) / S;
    out[k++] = (py - home[1]!) / S;
    out[k++] = size / S;
    for (let i = 1; i < 21; i++) {
      out[k++] = (hand[i]!.x - px) / size;
      out[k++] = (hand[i]!.y - py) / size;
    }
    for (let i = 1; i < 21; i++) out[k++] = hand[i]!.z / size;
    TIPS.forEach((t, n) => {
      // each fingertip measured from its own resting spot
      out[k++] = (hand[t]!.x - home[3 + n * 2]!) / S;
      out[k++] = (hand[t]!.y - home[4 + n * 2]!) / S;
    });
    for (const t of TIPS) {
      out[k++] = before ? (hand[t]!.x - before[t]!.x) / S : NaN;
      out[k++] = before ? (hand[t]!.y - before[t]!.y) / S : NaN;
    }
    for (const t of TIPS) out[k++] = (hand[t]!.y - hand[t - 3]!.y) / size;
  }
}
