import { describe, expect, it } from 'vitest';
import { applyHomography, cameraFromHomography, homographyFrom, imageToPlane, planeToImage, type PlaneCamera, type Pt } from './geometry';
import { findTap, handFromLandmarks, HandTracker, type Frame } from './fingers';
import { readFileSync } from 'node:fs';
import { buildLexicon, decodeWord } from './decoder';
import { KEYS, keyAt, letterProbs, pressKey } from './layout';
import { TRAINING_SETS, trainingTap } from './training';
import { OnsetDetector, SpikeDetector } from './triggers';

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

describe('camera from the keyboard outline', () => {
  // A phone 8 key-units (15 cm) above the desk, 13 units behind the keyboard's middle, looking at it.
  const W = 960;
  const H = 1280;
  const f = 900;
  const eye = { x: 5.5, y: -11, z: -8 }; // plane z points into the desk here, so "up" is negative z
  const target = { x: 5.5, y: 2, z: 0 };
  const norm = (v: number[]) => v.map((c) => c / Math.hypot(...v));
  const crossV = (a: number[], b: number[]) => [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
  const fwd = norm([target.x - eye.x, target.y - eye.y, target.z - eye.z]);
  const right = norm(crossV(fwd, [0, 0, -1]));
  const down = crossV(fwd, right);
  const project = (x: number, y: number, z: number): Pt => {
    const d = [x - eye.x, y - eye.y, z - eye.z];
    const c = [right, down, fwd].map((axis) => axis[0]! * d[0]! + axis[1]! * d[1]! + axis[2]! * d[2]!);
    return { x: (f * c[0]!) / c[2]! + W / 2, y: (f * c[1]!) / c[2]! + H / 2 };
  };
  const rect: Pt[] = [{ x: 0, y: 0 }, { x: 11, y: 0 }, { x: 11, y: 4 }, { x: 0, y: 4 }];
  const toPixels = homographyFrom(rect, rect.map((c) => project(c.x, c.y, 0)))!;
  const cam = cameraFromHomography(toPixels, W, H, { x: 5.5, y: 2 }) as PlaneCamera;

  it('recovers focal length and viewing angle', () => {
    expect(cam.f).toBeCloseTo(f, 3);
    expect(cam.elevationDeg).toBeCloseTo((Math.atan2(8, 13) * 180) / Math.PI, 3);
  });

  it('puts a raised fingertip on the key under it, where the flat mapping is a row out', () => {
    const lift = 7 / 19; // 7 mm in key units
    const seen = project(6.75, 1.5, -lift); // middle of a fingertip resting on J
    const flat = applyHomography(homographyFrom(rect.map((c) => project(c.x, c.y, 0)), rect)!, seen);
    expect(Math.abs(flat.y - 1.5)).toBeGreaterThan(0.4);
    const fixed = imageToPlane(cam, seen, lift)!;
    expect(fixed.x).toBeCloseTo(6.75, 6);
    expect(fixed.y).toBeCloseTo(1.5, 6);
    const again = planeToImage(cam, { x: 6.75, y: 1.5 }, lift);
    expect(again.x).toBeCloseTo(seen.x, 4);
    expect(again.y).toBeCloseTo(seen.y, 4);
  });

  it('gives up on a square-on view, which has no perspective to measure', () => {
    const flatOn = homographyFrom(rect, rect.map((c) => ({ x: 100 + c.x * 60, y: 300 + c.y * 60 })))!;
    expect(cameraFromHomography(flatOn, W, H, { x: 5.5, y: 2 })).toBeNull();
    expect(cameraFromHomography(flatOn, W, H, { x: 5.5, y: 2 }, 900)?.f).toBe(900);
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

describe('autocorrect', () => {
  const lexicon = buildLexicon(readFileSync('public/words-en.txt', 'utf8'));
  const centre = (ch: string) => {
    const k = KEYS.find((key) => key.id === ch)!;
    return { x: k.x + k.w / 2, y: k.y + 0.5 };
  };
  /** Taps for a word, each pushed off its key by (dx, dy) key units. */
  const taps = (word: string, offsets: [number, number][] = []) =>
    [...word].map((ch, i) => {
      const c = centre(ch);
      const [dx, dy] = offsets[i] ?? [0, 0];
      return letterProbs(c.x + dx, c.y + dy);
    });

  it('gives sensible odds for a tap', () => {
    const p = letterProbs(centre('g').x, centre('g').y);
    const sum = Object.values(p).reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 9);
    expect(Object.entries(p).sort((a, b) => b[1] - a[1])[0]![0]).toBe('g');
    expect(p['t']!).toBeGreaterThan(p['p']!);
  });

  it('keeps clean typing as typed', () => {
    for (const w of ['the', 'quick', 'brown', 'jumps', 'liquor', 'a']) expect(decodeWord(taps(w), lexicon).word).toBe(w);
  });

  it('repairs taps that slipped a whole row', () => {
    // "quick" with the u struck on the home row (j) and the k on the row above (i)
    const slipped = taps('quick', [[0, 0], [0.25, 1], [0, 0], [0, 0], [-0.25, -1]]);
    const out = decodeWord(slipped, lexicon);
    expect(out.literal).not.toBe('quick');
    expect(out.word).toBe('quick');
  });

  it('repairs a sentence typed consistently off-centre', () => {
    const words = 'the quick brown fox jumps over the lazy dog'.split(' ');
    const fixed = words.map((w) => decodeWord(taps(w, [...w].map(() => [0.1, 0.3] as [number, number])), lexicon).word);
    expect(fixed.join(' ')).toBe(words.join(' '));
    // and with no offset at all, less common words must survive untouched
    for (const w of ['lazy', 'dog', 'jugs', 'dozen', 'fox']) expect(decodeWord(taps(w), lexicon).word).toBe(w);
  });

  it('leaves a clearly typed unknown word alone', () => {
    expect(decodeWord(taps('zxqvj'), lexicon).word).toBe('zxqvj');
  });
});

describe('onset detector', () => {
  /** A tap as recorded: a jump within one reading, then a ring-down over about 100 ms. */
  const tapShape = (peak: number) => [peak * 0.5, peak, peak * 0.8, peak * 0.6, ...Array.from({ length: 16 }, (_, i) => peak * 0.3 * 0.8 ** i)];
  function run(events: { at: number; peak: number }[], lengthMs: number): number[] {
    const d = new OnsetDetector({ rise: 3, quietRatio: 6, floor: 0.0003, refractoryMs: 70 });
    const levels = Array.from({ length: Math.ceil(lengthMs / 5.33) }, (_, i) => 0.0001 + 0.00005 * Math.sin(i * 1.7));
    for (const e of events) tapShape(e.peak).forEach((v, k) => (levels[Math.round(e.at / 5.33) + k]! += v));
    const fired: number[] = [];
    levels.forEach((v, i) => d.push(v, i * 5.33) && fired.push(Math.round(i * 5.33)));
    return fired;
  }

  it('stays silent in a quiet room', () => {
    expect(run([], 3000)).toEqual([]);
  });

  it('hears soft taps, including one landing on the tail of another', () => {
    const fired = run([{ at: 1000, peak: 0.002 }, { at: 1130, peak: 0.004 }, { at: 1600, peak: 0.0015 }, { at: 2400, peak: 0.006 }], 3000);
    expect(fired).toHaveLength(4);
    [1000, 1130, 1600, 2400].forEach((t, i) => expect(Math.abs(fired[i]! - t)).toBeLessThan(15));
  });

  it('does not let a long burst of typing deafen it', () => {
    const burst = Array.from({ length: 30 }, (_, i) => ({ at: 500 + i * 150, peak: 0.003 }));
    expect(run(burst, 5500)).toHaveLength(30);
  });
});

describe('training sessions', () => {
  it('uses only letters and spaces, and every set covers the alphabet', () => {
    for (const set of TRAINING_SETS) {
      for (const s of set) expect(s).toMatch(/^[a-z]+( [a-z]+)*$/);
      expect(new Set(set.join('').replace(/ /g, '')).size).toBe(26);
    }
  });

  it('labels taps in order and finishes after the last sentence', () => {
    let state = { set: 0, sentence: 0, position: 0 };
    let typed = '';
    let finished = false;
    const total = TRAINING_SETS[0]!.join('').length;
    for (let i = 0; i < total; i++) {
      expect(finished).toBe(false);
      const step = trainingTap(state);
      typed += step.label;
      state = step.state;
      finished = step.finished;
    }
    expect(typed).toBe(TRAINING_SETS[0]!.join(''));
    expect(finished).toBe(true);
  });
});
