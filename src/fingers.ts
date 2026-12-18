// Which finger tapped, and where. Hands are tracked frame to frame; when a tap is heard, the
// finger that moved most (relative to its own hand) around that moment is the one that struck.

import { dist, type Pt } from './geometry';

/** Landmark indices of the five fingertips (thumb to little finger) in the hand model. */
export const TIP_INDICES = [4, 8, 12, 16, 20] as const;
const PALM_INDICES = [0, 5, 9, 13, 17] as const;

export interface HandSample {
  id: number;
  palm: Pt;
  /** Wrist to middle knuckle: the scale all movement is measured against. */
  size: number;
  tips: Pt[];
}

export interface Frame {
  t: number;
  hands: HandSample[];
}

export interface TapGuess {
  handId: number;
  finger: number;
  /** Fingertip position (image coordinates, 0..1) at the moment of the tap. */
  at: Pt;
  score: number;
}

export function handFromLandmarks(id: number, lm: readonly Pt[]): HandSample {
  let px = 0;
  let py = 0;
  for (const i of PALM_INDICES) {
    px += lm[i]!.x;
    py += lm[i]!.y;
  }
  const palm = { x: px / PALM_INDICES.length, y: py / PALM_INDICES.length };
  return {
    id,
    palm,
    size: Math.max(dist(lm[0]!, lm[9]!), 1e-6),
    tips: TIP_INDICES.map((i) => ({ x: lm[i]!.x, y: lm[i]!.y })),
  };
}

/** Gives each detected hand a stable id by matching it to the nearest hand of the last frame. */
export class HandTracker {
  private previous: { id: number; palm: Pt }[] = [];
  private nextId = 1;

  assign(hands: readonly (readonly Pt[])[]): HandSample[] {
    const free = [...this.previous];
    const out: HandSample[] = [];
    for (const lm of hands) {
      const sample = handFromLandmarks(0, lm);
      let best = -1;
      let bestD = 0.25; // a hand does not jump a quarter of the image between frames
      free.forEach((p, i) => {
        const d = dist(p.palm, sample.palm);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      });
      sample.id = best >= 0 ? free.splice(best, 1)[0]!.id : this.nextId++;
      out.push(sample);
    }
    this.previous = out.map((h) => ({ id: h.id, palm: h.palm }));
    return out;
  }
}

export interface TapWindow {
  /** Frames from this long before the tap count as its movement (ms). */
  beforeMs: number;
  afterMs: number;
  /** A finger must move at least this far (in hand sizes) to be accepted as the tapper. */
  minScore: number;
}

function extent(points: readonly Pt[]): number {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  return points.length ? Math.hypot(maxX - minX, maxY - minY) : 0;
}

/**
 * Score every fingertip by how far it travelled around `tapTime` and return them best first.
 * Movement relative to the palm counts fully (a finger striking from a resting hand); movement
 * of the whole hand counts a little (one-finger pecking), which also tells the hands apart.
 */
export function rankFingers(frames: readonly Frame[], tapTime: number, win: TapWindow): TapGuess[] {
  let inWindow = frames.filter((f) => f.t >= tapTime - win.beforeMs && f.t <= tapTime + win.afterMs);
  if (inWindow.length < 3) {
    // A slow camera puts too few pictures in the window: take the nearest one on each side too.
    const before = frames.filter((f) => f.t < tapTime - win.beforeMs).pop();
    const after = frames.find((f) => f.t > tapTime + win.afterMs);
    inWindow = [...(before ? [before] : []), ...inWindow, ...(after ? [after] : [])];
  }
  if (inWindow.length < 2) return [];

  const tracks = new Map<string, { handId: number; finger: number; rel: Pt[]; abs: Pt[]; at: Pt; atDt: number }>();
  for (const frame of inWindow) {
    for (const hand of frame.hands) {
      hand.tips.forEach((tip, finger) => {
        const key = `${hand.id}:${finger}`;
        let tr = tracks.get(key);
        if (!tr) {
          tr = { handId: hand.id, finger, rel: [], abs: [], at: tip, atDt: Infinity };
          tracks.set(key, tr);
        }
        tr.rel.push({ x: (tip.x - hand.palm.x) / hand.size, y: (tip.y - hand.palm.y) / hand.size });
        tr.abs.push({ x: tip.x / hand.size, y: tip.y / hand.size });
        const dt = Math.abs(frame.t - tapTime);
        if (dt < tr.atDt) {
          tr.atDt = dt;
          tr.at = tip;
        }
      });
    }
  }

  const guesses: TapGuess[] = [];
  for (const tr of tracks.values()) {
    if (tr.rel.length < 2) continue;
    guesses.push({
      handId: tr.handId,
      finger: tr.finger,
      at: tr.at,
      score: extent(tr.rel) + 0.3 * extent(tr.abs),
    });
  }
  return guesses.sort((a, b) => b.score - a.score);
}

/** The finger that tapped at `tapTime`, or null if nothing moved enough to be a real tap. */
export function findTap(frames: readonly Frame[], tapTime: number, win: TapWindow): TapGuess | null {
  const best = rankFingers(frames, tapTime, win)[0];
  return best && best.score >= win.minScore ? best : null;
}
