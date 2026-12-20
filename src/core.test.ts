import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FeatureTracker } from './features';
import { KeyModel, type ModelFile } from './model';
import { buildLexicon, evidence, SentenceDecoder } from './sentence';
import { TRAINING_SETS, trainingTap } from './training';
import { OnsetDetector } from './triggers';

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

describe('predictive sentence decoding', () => {
  const lexicon = buildLexicon(readFileSync('public/words-en.txt', 'utf8'));
  const NEIGHBOURS: Record<string, string> = { t: 'ry', h: 'gj', e: 'wr', q: 'wa', u: 'yi', i: 'uo', c: 'xv', k: 'jl', b: 'vn', r: 'et', o: 'ip', w: 'qe', n: 'bm', s: 'ad', a: 'sq', l: 'ko', d: 'sf', m: 'n', g: 'fh', p: 'o', y: 'tu', f: 'dg', v: 'cb', x: 'zc', j: 'hk', z: 'x' };
  /** A tap the model is unsure about: `sure` on the intended key, the rest on its neighbours. */
  const tap = (ch: string, sure: number) => {
    if (ch === ' ') return evidence({ ' ': sure, b: (1 - sure) / 2, n: (1 - sure) / 2 });
    const near = NEIGHBOURS[ch] ?? 'e';
    const probs: Record<string, number> = { [ch]: sure, ' ': 0.02 };
    for (const n of near) probs[n] = (probs[n] ?? 0) + (0.98 - sure) / near.length;
    return evidence(probs);
  };
  const type = (d: SentenceDecoder, text: string, sure: number | ((i: number) => number)) =>
    [...text].forEach((ch, i) => d.push(tap(ch, typeof sure === 'number' ? sure : sure(i))));

  it('reads clean typing back, word by word as it arrives', () => {
    const d = new SentenceDecoder(lexicon);
    type(d, 'the quick', 0.9);
    expect(d.text()).toBe('the quick');
    type(d, ' brown fox ', 0.9);
    expect(d.text()).toBe('the quick brown fox ');
  });

  it('recovers a sentence when the intended key is only the second guess on many taps', () => {
    const d = new SentenceDecoder(lexicon);
    // every third tap favours a neighbouring key over the intended one
    type(d, 'i think we should book a table for six people', (i) => (i % 3 === 0 ? 0.35 : 0.8));
    expect(d.text()).toBe('i think we should book a table for six people');
  });

  it('revises an earlier word once later taps arrive, and undoes taps', () => {
    const d = new SentenceDecoder(lexicon);
    type(d, 'th', 0.6);
    const early = d.text();
    type(d, 'ank you', 0.6);
    expect(d.text()).toBe('thank you');
    expect(early).not.toBe('thank you');
    d.pop(5);
    expect(d.length).toBe(4);
    type(d, 'k', 0.6);
    expect(d.text()).toBe('thank');
    d.clear();
    expect(d.text()).toBe('');
  });

  it('finds the spaces itself when a space tap is unclear', () => {
    const d = new SentenceDecoder(lexicon);
    const taps = [...'could you pass me the salt'].map((ch) => tap(ch, ch === ' ' ? 0.45 : 0.85));
    taps.forEach((t) => d.push(t));
    expect(d.text()).toBe('could you pass me the salt');
  });
});

describe('model inputs and outputs match the training code', () => {
  interface Fixture {
    frames: { t: number; hands: { lm: number[] }[] }[];
    taps: number[];
    features: (number | null)[][];
    model: ModelFile;
    probabilities: number[][];
  }
  const fx = JSON.parse(readFileSync('src/fixtures/parity.json', 'utf8')) as Fixture;
  const hand = (lm: number[]) => Array.from({ length: 21 }, (_, i) => ({ x: lm[i * 3]!, y: lm[i * 3 + 1]!, z: lm[i * 3 + 2]! }));

  it('derives the same inputs from the same pictures', () => {
    // The app sees pictures as they arrive and decides each tap once the pictures after it are in.
    const tracker = new FeatureTracker();
    let next = 0;
    const got: Float64Array[] = [];
    const last = fx.frames[fx.frames.length - 1]!.t;
    for (const f of fx.frames) {
      tracker.push(f.t, f.hands.map((h) => hand(h.lm)));
      while (next < fx.taps.length && (f.t >= fx.taps[next]! + 150 || f.t === last)) got.push(tracker.features(fx.taps[next++]!));
    }
    expect(got).toHaveLength(fx.taps.length);
    let compared = 0;
    got.forEach((row, t) => {
      row.forEach((v, i) => {
        const want = fx.features[t]![i]!;
        if (want === null) expect(Number.isNaN(v)).toBe(true);
        else {
          expect(v).toBeCloseTo(want, 6);
          compared++;
        }
      });
    });
    expect(compared).toBeGreaterThan(20000);
  });

  it('computes the same probabilities from the same inputs', () => {
    const model = new KeyModel(fx.model);
    fx.features.forEach((row, t) => {
      const p = model.predict(row.map((v) => (v === null ? NaN : v)));
      p.forEach((v, i) => expect(v).toBeCloseTo(fx.probabilities[t]![i]!, 6));
      expect([...p].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
    });
  });
});
