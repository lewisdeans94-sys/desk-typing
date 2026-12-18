import { KEYBOARD_HEIGHT, KEYBOARD_WIDTH, KEYS, KEY_PITCH_MM } from './layout';

const board = document.getElementById('board')!;
const mm = (units: number) => `${units * KEY_PITCH_MM}mm`;
board.style.width = mm(KEYBOARD_WIDTH);
board.style.height = mm(KEYBOARD_HEIGHT);

for (const key of KEYS) {
  const el = document.createElement('div');
  el.className = 'key';
  el.textContent = key.label;
  Object.assign(el.style, { left: mm(key.x), top: mm(key.y), width: mm(key.w), height: mm(1) });
  board.append(el);
}

// Corner markers, numbered like the drag handles in the app: clockwise from the Q corner.
const corners: [number, number][] = [[0, 0], [KEYBOARD_WIDTH, 0], [KEYBOARD_WIDTH, KEYBOARD_HEIGHT], [0, KEYBOARD_HEIGHT]];
corners.forEach(([x, y], i) => {
  const el = document.createElement('div');
  el.className = 'corner';
  el.textContent = String(i + 1);
  Object.assign(el.style, { left: mm(x), top: mm(y) });
  board.append(el);
});
