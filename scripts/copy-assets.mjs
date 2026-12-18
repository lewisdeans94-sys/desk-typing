// Puts the hand-tracking runtime (WASM) and model into public/ so the app serves them itself
// and needs no third-party host at run time. Runs before dev and build.
import { cp, mkdir, stat, writeFile } from 'node:fs/promises';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const MODEL_PATH = 'public/models/hand_landmarker.task';

await mkdir('public/wasm', { recursive: true });
await cp('node_modules/@mediapipe/tasks-vision/wasm', 'public/wasm', { recursive: true });

const have = await stat(MODEL_PATH).then((s) => s.size > 1_000_000, () => false);
if (!have) {
  await mkdir('public/models', { recursive: true });
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`Model download failed: ${res.status}`);
  await writeFile(MODEL_PATH, Buffer.from(await res.arrayBuffer()));
  console.log('Downloaded hand model');
}
