import { describe, expect, it } from 'vitest';
import { applyHomography, homographyFrom, type Pt } from './geometry';
import { findTap, handFromLandmarks, HandTracker, type Frame } from './fingers';
import { KEYS, keyAt, pressKey } from './layout';
import { SpikeDetector } from './triggers';

describe('homography', () => {
  const quad: Pt[] = [{ x: 0.2, y: 0.3 }, { x: 0.8, y: 0.35 }, { x: 0.7, y: 0.7 }, { x: 0.25, y: 0.75 }];
  const rect: Pt[] = [{ x: 0, y: 0 }, { x: 11, y: 0 }, { x: 11, y: 4 }, { x: 0, y: 4 }];

  it('maps the four corners exactly and round-trips inner points', () => {
    const h = homographyFrom(quad, rect)!;
    const back = homographyFrom(rect, quad)!;
    quad.forEach((q, i) => {
      const p = applyHomography(h, q);
      expect(p.x).toBeCloseTo(rect[i]!.x, 9);
      expect(p.y).toBeCloseTo(rect[i]!.y, 9);
    });
    const inner = { x: 3.3, y: 1.7 };
    const there = applyHomography(h, applyHomography(back, inner));
    expect(there.x).toBeCloseTo(inner.x, 9);
    expect(there.y).toBeCloseTo(inner.y, 9);
  });

  it('refuses a degenerate quad', () => {
    const line: Pt[] = [{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 2 }, { x: 3, y: 3 }];
    expect(homographyFrom(line, rect)).toBeNull();
  });
});

describe('layout', () => {
  it('has no overlapping keys and stays inside the board', () => {
    for (const a of KEYS) {
      expect(a.x).toBeGreaterThanOrEqual(0);
      expect(a.x + a.w).toBeLessThanOrEqual(11);
      for (const b of KEYS) {
        if (a === b || a.y !== b.y) continue;
        expect(a.x + a.w <= b.x + 1e-9 || b.x + b.w <= a.x + 1e-9).toBe(true);
      }
    }
  });

  it('finds keys by position, with a little slack, and nothing far away', () => {
    expect(keyAt(0.5, 0.5)?.id).toBe('q');
    expect(keyAt(4.75, 1.5)?.id).toBe('g'); // home row is offset a quarter key
    expect(keyAt(5, 3.5)?.id).toBe('space');
    expect(keyAt(10.5, 0.5)?.id).toBe('backspace');
    expect(keyAt(-0.2, 0.5)?.id).toBe('q');
    expect(keyAt(0.5, 3.9)).toBeNull();
    expect(keyAt(5, -1)).toBeNull();
  });

  it('types, shifts once, and deletes', () => {
    let s = { text: '', shift: false };
    for (const id of ['shift', 'h', 'i', 'space', 'x', 'backspace', '?', 'enter']) s = pressKey(s, id);
    expect(s.text).toBe('Hi ?\n');
    expect(s.shift).toBe(false);
  });
});

describe('spike detector', () => {
  it('fires once on a jump above the background and respects the quiet period', () => {
    const d = new SpikeDetector({ ratio: 4, floor: 0.01, refractoryMs: 90 });
    let fired = 0;
    for (let t = 0; t < 1000; t += 8) if (d.push(0.004, t)) fired++;
    expect(fired).toBe(0);
    expect(d.push(0.2, 1000)).toBe(true);
    expect(d.push(0.2, 1008)).toBe(false); // same tap still ringing
    expect(d.push(0.004, 1050)).toBe(false);
    expect(d.push(0.2, 1200)).toBe(true);
  });

  it('does not let loud taps raise the background', () => {
    const d = new SpikeDetector({ ratio: 4, floor: 0.01, refractoryMs: 90 });
    for (let t = 0; t < 400; t += 8) d.push(0.004, t);
    const before = d.background;
    for (let t = 400; t < 480; t += 8) d.push(0.3, t);
    expect(d.background).toBeCloseTo(before, 6);
  });
});

/** A flat hand of 21 landmarks: wrist at the bottom, five fingertips in a row above it. */
function hand(cx: number, lift: Partial<Record<number, number>> = {}): Pt[] {
  const lm: Pt[] = Array.from({ length: 21 }, () => ({ x: cx, y: 0.6 }));
  lm[0] = { x: cx, y: 0.7 };
  [5, 9, 13, 17].forEach((i, k) => (lm[i] = { x: cx - 0.03 + k * 0.02, y: 0.6 }));
  [4, 8, 12, 16, 20].forEach((i, k) => (lm[i] = { x: cx - 0.04 + k * 0.02, y: 0.5 - (lift[k] ?? 0) }));
  return lm;
}

describe('finger selection', () => {
  const win = { beforeMs: 130, afterMs: 70, minScore: 0.05 };

  /** Two hands at rest; `finger` of the hand at `cx` lifts and strikes at t = 500. */
  function session(cx: number, finger: number, height: number): Frame[] {
    const tracker = new HandTracker();
    const frames: Frame[] = [];
    for (let t = 0; t <= 700; t += 33) {
      const phase = Math.max(0, 1 - Math.abs(t - 440) / 60); // up and back down just before 500
      const moving = { [finger]: height * phase };
      frames.push({ t, hands: tracker.assign([hand(0.3, cx === 0.3 ? moving : {}), hand(0.7, cx === 0.7 ? moving : {})]) });
    }
    return frames;
  }

  it('picks the finger that moved, on the right hand, at its resting spot', () => {
    const frames = session(0.7, 1, 0.03);
    const tap = findTap(frames, 500, win)!;
    expect(tap.finger).toBe(1);
    expect(tap.at.x).toBeCloseTo(0.68, 6);
    expect(tap.at.y).toBeCloseTo(0.5, 2);
    const rightHandId = frames[0]!.hands[1]!.id;
    expect(tap.handId).toBe(rightHandId);
  });

  it('ignores a tap sound when no finger moved', () => {
    expect(findTap(session(0.3, 2, 0), 500, win)).toBeNull();
  });

  it('keeps hand ids stable when the detector swaps the order', () => {
    const tracker = new HandTracker();
    const [a, b] = tracker.assign([hand(0.3), hand(0.7)]);
    const [b2, a2] = tracker.assign([hand(0.71), hand(0.29)]);
    expect(a2!.id).toBe(a!.id);
    expect(b2!.id).toBe(b!.id);
  });

  it('measures the hand from its landmarks', () => {
    const h = handFromLandmarks(1, hand(0.5));
    expect(h.tips).toHaveLength(5);
    expect(h.size).toBeCloseTo(Math.hypot(0.01, 0.1), 6);
  });
});
