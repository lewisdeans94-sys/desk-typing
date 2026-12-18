// The keyboard drawn on the desk, in key units: one unit is one key pitch (19 mm when printed).

export interface Key {
  /** What the key does: a character, or 'backspace' | 'enter' | 'shift' | 'space'. */
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
}

export const KEYBOARD_WIDTH = 11;
export const KEYBOARD_HEIGHT = 4;
/** Printed size of one key unit. */
export const KEY_PITCH_MM = 19;

function row(chars: string, x0: number, y: number): Key[] {
  return [...chars].map((ch, i) => ({ id: ch, label: ch.toUpperCase(), x: x0 + i, y, w: 1 }));
}

export const KEYS: readonly Key[] = [
  ...row('qwertyuiop', 0, 0),
  { id: 'backspace', label: '⌫', x: 10, y: 0, w: 1 },
  ...row('asdfghjkl', 0.25, 1),
  { id: 'enter', label: '⏎', x: 9.25, y: 1, w: 1.75 },
  { id: 'shift', label: '⇧', x: 0, y: 2, w: 0.75 },
  ...row('zxcvbnm,.', 0.75, 2),
  { id: '?', label: '?', x: 9.75, y: 2, w: 1.25 },
  { id: 'space', label: 'space', x: 2.25, y: 3, w: 6 },
];

/** How far outside a key (in key units) a tap may land and still count for it. */
export const KEY_SLACK = 0.35;

/** The key at a point in key units: the one containing it, else the nearest within the slack. */
export function keyAt(u: number, v: number, slack = KEY_SLACK): Key | null {
  let best: Key | null = null;
  let bestD = Infinity;
  for (const k of KEYS) {
    const dx = Math.max(k.x - u, 0, u - (k.x + k.w));
    const dy = Math.max(k.y - v, 0, v - (k.y + 1));
    const d = Math.hypot(dx, dy);
    if (d < bestD) {
      bestD = d;
      best = k;
    }
  }
  return bestD <= slack ? best : null;
}

/** How unsure a tap's position is, in key units. Rows are harder to tell apart than columns. */
export const TAP_SPREAD = { x: 0.4, y: 0.6 };

/** The letters a tap at a point in key units could have meant, with probabilities summing to 1. */
export function letterProbs(u: number, v: number, spread = TAP_SPREAD): Record<string, number> {
  const probs: Record<string, number> = {};
  let total = 0;
  for (const k of KEYS) {
    if (!/^[a-z]$/.test(k.id)) continue;
    const dx = (u - (k.x + k.w / 2)) / spread.x;
    const dy = (v - (k.y + 0.5)) / spread.y;
    const p = Math.exp(-(dx * dx + dy * dy) / 2);
    probs[k.id] = p;
    total += p;
  }
  if (total > 0) for (const id in probs) probs[id]! /= total;
  return probs;
}

export interface TextState {
  text: string;
  shift: boolean;
}

/** Apply a key press to the typed text. Shift is one-shot: it capitalises the next letter only. */
export function pressKey(state: TextState, id: string): TextState {
  switch (id) {
    case 'backspace':
      return { text: state.text.slice(0, -1), shift: false };
    case 'enter':
      return { text: state.text + '\n', shift: false };
    case 'space':
      return { text: state.text + ' ', shift: false };
    case 'shift':
      return { text: state.text, shift: !state.shift };
    default:
      return { text: state.text + (state.shift ? id.toUpperCase() : id), shift: false };
  }
}
