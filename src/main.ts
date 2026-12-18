import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import {
  applyHomography,
  cameraFromHomography,
  homographyFrom,
  imageToPlane,
  type Homography,
  type PlaneCamera,
  type Pt,
} from './geometry';
import { buildLexicon, decodeWord, type KeyProbs, type Lexicon } from './decoder';
import { findTap, HandTracker, rankFingers, type Frame, type HandSample } from './fingers';
import { KEYBOARD_HEIGHT, KEYBOARD_WIDTH, KEYS, KEY_PITCH_MM, keyAt, letterProbs, pressKey, type TextState } from './layout';
import { downloadFile, SAMPLE_MAX_MS, SAMPLE_PROMPT, SampleRecorder, shareFiles, type SampleFiles } from './sample';
import { TRAINING_SETS, trainingTap, type TrainingState } from './training';
import { OnsetDetector, recentPeak, SpikeDetector } from './triggers';

// ---------- Settings and saved state ----------

interface Settings {
  rotate: boolean;
  backCamera: boolean;
  /** A specific camera picked in Settings (its device id), or '' to choose by front/back. */
  cameraId: string;
  showHands: boolean;
  /** Microphone sensitivity: how many times the room's quiet level a tap must reach. */
  tapRatio: number;
  useMotion: boolean;
  motionRatio: number;
  minScore: number;
  lagMs: number;
  /** How far above the desk the tracked middle of a fingertip is when it touches (mm). */
  tipHeightMm: number;
  autocorrect: boolean;
}

const DEFAULTS: Settings = {
  rotate: true,
  backCamera: false,
  cameraId: '',
  showHands: true,
  tapRatio: 6,
  useMotion: false,
  motionRatio: 5,
  minScore: 0.05,
  lagMs: 60,
  tipHeightMm: 7,
  autocorrect: true,
};

function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...fallback, ...JSON.parse(raw) } : fallback;
  } catch {
    return fallback;
  }
}

function save(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage can be unavailable (private browsing); the app still works for this visit.
  }
}

const settings = load('desk-typing.settings', DEFAULTS);

/** Keyboard corners in raw camera coordinates (0..1), clockwise from the Q corner. */
function defaultQuad(): Pt[] {
  // A sensible trapezoid as seen on screen; converted to camera coordinates if the view is turned.
  const shown: Pt[] = [
    { x: 0.18, y: 0.36 },
    { x: 0.82, y: 0.36 },
    { x: 0.74, y: 0.72 },
    { x: 0.26, y: 0.72 },
  ];
  return shown.map(toCamera);
}

function toCamera(p: Pt): Pt {
  return settings.rotate ? { x: 1 - p.x, y: 1 - p.y } : p;
}

const savedQuad = load<{ quad: Pt[] | null }>('desk-typing.quad', { quad: null }).quad;
let quad: Pt[] = savedQuad ?? defaultQuad();
/** True once the user has lined the keyboard up; until then the whole picture is shown. */
let placed = savedQuad !== null;

/** The part of the camera picture shown on screen, in picture coordinates (0..1). */
interface View {
  x: number;
  y: number;
  w: number;
  h: number;
}
const FULL_VIEW: View = { x: 0, y: 0, w: 1, h: 1 };
let view: View = FULL_VIEW;

/** Just the keyboard and a little around it; the whole picture while it is being placed. */
function keyboardView(showAll: boolean): View {
  if (showAll || !placed) return FULL_VIEW;
  const xs = quad.map((q) => q.x);
  const ys = quad.map((q) => q.y);
  const bw = Math.max(...xs) - Math.min(...xs);
  const bh = Math.max(...ys) - Math.min(...ys);
  if (bw < 0.05 || bh < 0.02) return FULL_VIEW;
  const x0 = Math.max(0, Math.min(...xs) - bw * 0.06);
  const x1 = Math.min(1, Math.max(...xs) + bw * 0.06);
  const y0 = Math.max(0, Math.min(...ys) - bh * 0.25);
  const y1 = Math.min(1, Math.max(...ys) + bh * 0.25);
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}
let toKeys: Homography | null = null; // camera image → key units
let toImage: Homography | null = null; // key units → camera image

const KEY_CORNERS: Pt[] = [
  { x: 0, y: 0 },
  { x: KEYBOARD_WIDTH, y: 0 },
  { x: KEYBOARD_WIDTH, y: KEYBOARD_HEIGHT },
  { x: 0, y: KEYBOARD_HEIGHT },
];

/** Where the camera is, worked out from the keyboard's outline. Null until the video is running. */
let camera: PlaneCamera | null = null;

function updateHomography(): void {
  toKeys = homographyFrom(quad, KEY_CORNERS);
  toImage = homographyFrom(KEY_CORNERS, quad);
  const video = document.getElementById('video') as HTMLVideoElement | null;
  const w = video?.videoWidth ?? 0;
  const h = video?.videoHeight ?? 0;
  const toPixels = w ? homographyFrom(KEY_CORNERS, quad.map((q) => ({ x: q.x * w, y: q.y * h }))) : null;
  // Fallback lens: a phone's front camera sees about 73° along its long side.
  camera = toPixels
    ? cameraFromHomography(toPixels, w, h, { x: KEYBOARD_WIDTH / 2, y: KEYBOARD_HEIGHT / 2 }, 0.68 * Math.max(w, h))
    : null;
}
updateHomography();

/** The spot on the keyboard (key units) under a fingertip seen at `at` (picture coordinates 0..1). */
function tipOnKeyboard(at: Pt, tipHeightMm = settings.tipHeightMm): Pt | null {
  if (camera) {
    const video = document.getElementById('video') as HTMLVideoElement;
    const p = imageToPlane(camera, { x: at.x * video.videoWidth, y: at.y * video.videoHeight }, tipHeightMm / KEY_PITCH_MM);
    if (p) return p;
  }
  return toKeys ? applyHomography(toKeys, at) : null;
}

// ---------- Elements ----------

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const canvas = $<HTMLCanvasElement>('overlay');
const ctx = canvas.getContext('2d')!;
const stage = $('stage');
const out = $('out');
const statusEl = $('status');
const hudEl = $('hud');
const btnStart = $<HTMLButtonElement>('btn-start');
const btnCalibrate = $<HTMLButtonElement>('btn-calibrate');
const settingsPanel = $('settings');

function setStatus(text: string): void {
  statusEl.textContent = text;
}

// ---------- Typed text ----------

let textState: TextState = { text: '', shift: false };

function renderText(): void {
  out.textContent = textState.text;
  out.classList.toggle('shift', textState.shift);
  out.scrollTop = out.scrollHeight;
}

// ---------- Hand tracking ----------

let landmarker: HandLandmarker | null = null;
const tracker = new HandTracker();
const sample = new SampleRecorder();
const frames: Frame[] = [];
let hands: HandSample[] = [];
let running = false;
let fps = 0;
let lastFrameAt = 0;
let lastVideoTime = -1;

async function createLandmarker(): Promise<HandLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(new URL('./wasm', document.baseURI).href);
  const options = (delegate: 'GPU' | 'CPU') => ({
    baseOptions: { modelAssetPath: new URL('./models/hand_landmarker.task', document.baseURI).href, delegate },
    runningMode: 'VIDEO' as const,
    numHands: 2,
  });
  // Add ?cpu to the address to skip the graphics chip, if tracking misbehaves on a device.
  if (new URLSearchParams(location.search).has('cpu')) return HandLandmarker.createFromOptions(fileset, options('CPU'));
  try {
    return await HandLandmarker.createFromOptions(fileset, options('GPU'));
  } catch {
    return await HandLandmarker.createFromOptions(fileset, options('CPU'));
  }
}

function processFrame(shownAt?: number): void {
  if (!running || !landmarker || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const clock = performance.now();
  // When the browser says when this picture reached the screen, trust that over "now": the page
  // may have been busy and be running late.
  const now = shownAt !== undefined && shownAt <= clock && clock - shownAt < 150 ? shownAt : clock;
  const result = landmarker.detectForVideo(video, now);
  hands = tracker.assign(result.landmarks);
  if (sample.active) {
    const sides = result.handedness.map((h) => h[0]?.categoryName ?? '');
    sample.frame(now, video.currentTime, result.landmarks, hands.map((h) => h.id), sides);
  }
  // The picture is older than the sound of the same tap; shift it back by the camera delay.
  frames.push({ t: now - settings.lagMs, hands });
  while (frames.length && frames[0]!.t < now - 1500) frames.shift();
  if (lastFrameAt) fps += (1000 / (now - lastFrameAt) - fps) * 0.1;
  lastFrameAt = now;
  resolveTaps(now);
}

function frameLoop(_now?: number, meta?: { presentationTime?: number }): void {
  processFrame(meta?.presentationTime);
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(frameLoop);
  else requestAnimationFrame(frameLoop);
}

// ---------- Tap triggers (microphone and motion sensor) ----------

const TAP_BEFORE_MS = 130;
const TAP_AFTER_MS = 70;
/** The microphone and the motion sensor both notice the same tap; merge them. */
const MERGE_MS = 70;

const micDetector = new OnsetDetector({ rise: 3, quietRatio: settings.tapRatio, floor: 0.0003, refractoryMs: 70 });
const motionDetector = new SpikeDetector({ ratio: settings.motionRatio, floor: 0.04, refractoryMs: 90 });
let micLevel = 0;
let motionLevel = 0;
let lastTrigger = -Infinity;
const pending: number[] = [];

interface Mark {
  at: Pt;
  t: number;
  hit: boolean;
}
let lastMark: Mark | null = null;
let flashKey: { id: string; t: number } | null = null;

function onTrigger(time: number, source: string): void {
  const used = running && !calibrating && time - lastTrigger >= MERGE_MS;
  sample.trigger(time, source, used);
  if (!used) return;
  lastTrigger = time;
  if (training) return trainingHeard(time);
  pending.push(time);
}

/** Decide each heard tap once the camera has caught up with it. */
function resolveTaps(now: number): void {
  const newest = frames[frames.length - 1]?.t ?? -Infinity;
  while (pending.length) {
    const time = pending[0]!;
    if (newest < time + TAP_AFTER_MS && now - time < 450) return;
    pending.shift();
    const win = { beforeMs: TAP_BEFORE_MS, afterMs: TAP_AFTER_MS, minScore: settings.minScore };
    const tap = findTap(frames, time, win);
    if (!tap) {
      const best = rankFingers(frames, time, win)[0];
      const sawHands = frames.some((f) => f.t > time - 500 && f.hands.length > 0);
      setStatus(
        best
          ? `Heard a tap, but no finger moved enough (${best.score.toFixed(3)}).`
          : sawHands
            ? 'Heard a tap, but the camera was too slow to see which finger.'
            : 'Heard a tap, but saw no hands. Keep whole hands in the picture.',
      );
      sample.tap({ t: time, key: null, why: best ? 'no finger moved enough' : 'no hands', score: best?.score ?? null });
      continue;
    }
    if (tuning) {
      lastMark = { at: tap.at, t: now, hit: true };
      tuning.push(tap.at);
      if (tuning.length >= TUNE_TAPS) finishTuning();
      else setStatus(`Tap the J key: ${tuning.length} of ${TUNE_TAPS}.`);
      continue;
    }
    const spot = tipOnKeyboard(tap.at);
    const key = spot ? keyAt(spot.x, spot.y) : null;
    lastMark = { at: tap.at, t: now, hit: !!key };
    sample.tap({ t: time, key: key?.id ?? null, hand: tap.handId, finger: tap.finger, score: tap.score, at: tap.at, spot });
    if (!key) {
      setStatus('Tap landed outside the keyboard.');
      continue;
    }
    const fixed = typeKey(key.id, spot);
    flashKey = { id: key.id, t: now };
    renderText();
    setStatus(fixed ? `${key.label}  ·  corrected “${fixed.from}” to “${fixed.to}”` : `${key.label}  ·  movement ${tap.score.toFixed(3)}`);
    if (fixed) sample.tap({ t: time, corrected: fixed });
  }
}

// ---------- Typing with autocorrect ----------

let lexicon: Lexicon | null = null;
fetch(new URL('./words-en.txt', document.baseURI).href)
  .then((r) => (r.ok ? r.text() : Promise.reject(new Error(String(r.status)))))
  .then((text) => (lexicon = buildLexicon(text)))
  .catch(() => (lexicon = null)); // no dictionary, no autocorrect; typing still works

/** The taps of the word being typed: what each could have been, and whether it was capitalised. */
let wordTaps: { probs: KeyProbs; upper: boolean }[] = [];

/** Apply a key press. When it ends a word, the word may be corrected: returns what changed. */
function typeKey(id: string, spot: Pt | null): { from: string; to: string } | null {
  let fixed: { from: string; to: string } | null = null;
  if (/^[a-z]$/.test(id)) {
    wordTaps.push({ probs: spot ? letterProbs(spot.x, spot.y) : { [id]: 1 }, upper: textState.shift });
  } else if (id === 'backspace') {
    wordTaps.pop();
  } else if (id !== 'shift') {
    // Space, Enter or punctuation: the word is finished.
    const n = wordTaps.length;
    if (settings.autocorrect && lexicon && n > 0 && textState.text.length >= n) {
      const typed = textState.text.slice(-n);
      const best = decodeWord(wordTaps.map((t) => t.probs), lexicon).word;
      const cased = [...best].map((ch, i) => (wordTaps[i]!.upper ? ch.toUpperCase() : ch)).join('');
      if (cased !== typed) {
        textState = { ...textState, text: textState.text.slice(0, -n) + cased };
        fixed = { from: typed, to: cased };
      }
    }
    wordTaps = [];
  }
  textState = pressKey(textState, id);
  return fixed;
}

// ---------- Tuning the aim ----------

const TUNE_TAPS = 5;
/** Fingertip positions collected while the user taps J; null when not tuning. */
let tuning: Pt[] | null = null;

function startTuning(): void {
  if (!started || !camera) {
    setStatus(started ? 'Place the keyboard first.' : 'Press Start first.');
    return;
  }
  tuning = [];
  setStatus(`Tap the J key ${TUNE_TAPS} times, the way you normally type.`);
}

/** Pick the fingertip height that puts the collected taps closest to the middle of J. */
function finishTuning(): void {
  const taps = tuning ?? [];
  tuning = null;
  const j = KEYS.find((k) => k.id === 'j')!;
  const target = { x: j.x + j.w / 2, y: j.y + 0.5 };
  let bestMm = settings.tipHeightMm;
  let bestErr = Infinity;
  for (let mm = 0; mm <= 20; mm += 0.5) {
    let err = 0;
    for (const at of taps) {
      const p = tipOnKeyboard(at, mm);
      err += p ? Math.hypot(p.x - target.x, p.y - target.y) : 99;
    }
    if (err < bestErr) {
      bestErr = err;
      bestMm = mm;
    }
  }
  const off = bestErr / Math.max(taps.length, 1);
  if (off > 1) {
    // Nowhere near J at any height: the outline is wrong, not the aim. Leave the setting alone.
    setStatus(`Those taps were ${off.toFixed(1)} keys from J, so the aim was not changed. Re-place the keyboard and try again.`);
    return;
  }
  settings.tipHeightMm = bestMm;
  save('desk-typing.settings', settings);
  syncRange('set-tip', 'out-tip', 'tipHeightMm');
  setStatus(`Aim tuned: fingertip height ${bestMm} mm.`);
}

function startAudio(stream: MediaStream): boolean {
  if (!stream.getAudioTracks().length) return false;
  const AudioCtx = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const audio = new AudioCtx();
  void audio.resume();
  const source = audio.createMediaStreamSource(stream);
  // A fingertip on a desk is a soft thud: nearly all of its sound is between 40 and 400 Hz.
  const lowCut = audio.createBiquadFilter();
  lowCut.type = 'highpass';
  lowCut.frequency.value = 40;
  const highpass = audio.createBiquadFilter(); // the end of the filter chain
  highpass.type = 'lowpass';
  highpass.frequency.value = 400;
  lowCut.connect(highpass);
  const silent = audio.createGain();
  silent.gain.value = 0; // Safari only runs nodes that lead to the output
  source.connect(lowCut);

  const heard = (level: number, time: number) => {
    micLevel = level;
    sample.mic(time, level);
    if (micDetector.push(level, time)) onTrigger(time, 'mic');
  };

  const pollAnalyser = () => {
    // Older browsers: sample the sound from the page. Scan everything since the last look, because
    // the page stalls for a few tens of milliseconds whenever it processes a camera picture.
    const analyser = audio.createAnalyser();
    analyser.fftSize = 2048;
    highpass.connect(analyser).connect(silent).connect(audio.destination);
    const buffer = new Float32Array(analyser.fftSize);
    let last = performance.now();
    setInterval(() => {
      analyser.getFloatTimeDomainData(buffer);
      const now = performance.now();
      const fresh = Math.min(buffer.length, Math.ceil(((now - last) / 1000) * audio.sampleRate) + 64);
      last = now;
      heard(recentPeak(buffer, fresh), now);
    }, 8);
  };

  if (!audio.audioWorklet) {
    pollAnalyser();
    return true;
  }
  audio.audioWorklet
    .addModule(new URL('./tap-worklet.js', document.baseURI).href)
    .then(() => {
      const meter = new AudioWorkletNode(audio, 'tap-meter', { numberOfOutputs: 1 });
      highpass.connect(meter).connect(silent).connect(audio.destination);
      // Messages carry the audio clock. They can arrive late but never early, so the smallest
      // gap recently seen between the page clock and the audio clock is the offset between them.
      // "Recently" matters: the phone pauses the audio clock whenever the app is in the background
      // (or a call or notification takes the sound), so an all-time minimum would go stale by
      // however long that pause was. Two one-second buckets give a minimum over the last 1-2 s.
      let bucketMin = Infinity;
      let lastBucketMin = Infinity;
      let inBucket = 0;
      meter.port.onmessage = (e: MessageEvent<[number, number]>) => {
        const [audioTime, level] = e.data;
        const gap = performance.now() - audioTime * 1000;
        if (gap < bucketMin) bucketMin = gap;
        if (++inBucket >= 190) {
          lastBucketMin = bucketMin;
          bucketMin = Infinity;
          inBucket = 0;
        }
        heard(level, audioTime * 1000 + Math.min(bucketMin, lastBucketMin));
      };
      // Coming back to the page: wake the sound up again if the phone suspended it.
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') void audio.resume();
      });
    })
    .catch(pollAnalyser);
  return true;
}

function startMotion(): void {
  const smooth = { x: 0, y: 0, z: 0 };
  window.addEventListener('devicemotion', (e) => {
    const a = e.acceleration?.x != null ? e.acceleration : e.accelerationIncludingGravity;
    if (!a || a.x == null || a.y == null || a.z == null) return;
    // Subtract the slow part (gravity, the phone settling) and keep the sharp jolt.
    smooth.x += (a.x - smooth.x) * 0.2;
    smooth.y += (a.y - smooth.y) * 0.2;
    smooth.z += (a.z - smooth.z) * 0.2;
    motionLevel = Math.hypot(a.x - smooth.x, a.y - smooth.y, a.z - smooth.z);
    const now = performance.now();
    sample.motion(now, a.x, a.y, a.z);
    if (motionDetector.push(motionLevel, now) && settings.useMotion) onTrigger(now, 'motion');
  });
}

async function askMotionPermission(): Promise<boolean> {
  const dm = window.DeviceMotionEvent as unknown as { requestPermission?: () => Promise<string> } | undefined;
  if (!dm) return false;
  if (typeof dm.requestPermission !== 'function') return true;
  try {
    return (await dm.requestPermission()) === 'granted';
  } catch {
    return false;
  }
}

// ---------- Camera ----------

let stream: MediaStream | null = null;
let audioStarted = false;

async function openCamera(withAudio: boolean): Promise<MediaStream> {
  const videoWants: MediaTrackConstraints = {
    ...(settings.cameraId ? { deviceId: { exact: settings.cameraId } } : { facingMode: settings.backCamera ? 'environment' : 'user' }),
    // 4:3 uses the whole sensor, so the camera sees more of the desk than the 16:9 video crop.
    width: { ideal: 1280 },
    height: { ideal: 960 },
  };
  // Phones "clean up" microphone sound for calls, which removes exactly the taps we listen for.
  const audioWants: MediaTrackConstraints = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  if (!withAudio) {
    try {
      return await navigator.mediaDevices.getUserMedia({ video: videoWants });
    } catch (err) {
      if (!settings.cameraId) throw err;
      // The saved camera is gone (ids can change): fall back to choosing by front/back.
      settings.cameraId = '';
      save('desk-typing.settings', settings);
      return openCamera(false);
    }
  }
  try {
    return await navigator.mediaDevices.getUserMedia({ video: videoWants, audio: audioWants });
  } catch {
    return openCamera(false); // no microphone, or the saved camera is gone
  }
}

async function showCamera(withAudio: boolean): Promise<void> {
  stream?.getVideoTracks().forEach((t) => t.stop());
  const next = await openCamera(withAudio);
  if (stream && !withAudio) stream.getAudioTracks().forEach((t) => next.addTrack(t));
  stream = next;
  video.srcObject = stream;
  await video.play();
}

let wakeLock: { release(): Promise<void> } | null = null;
async function keepAwake(): Promise<void> {
  try {
    const nav = navigator as Navigator & { wakeLock?: { request(type: 'screen'): Promise<{ release(): Promise<void> }> } };
    wakeLock = (await nav.wakeLock?.request('screen')) ?? null;
  } catch {
    wakeLock = null;
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && running) void keepAwake();
});

let started = false;
async function start(): Promise<void> {
  btnStart.disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('This browser cannot open the camera here. Open the page over https in Safari.');
    }
    // Ask for motion first: iOS only shows that prompt straight after a tap.
    const motionOk = await askMotionPermission();
    setStatus('Opening the camera…');
    await showCamera(true);
    audioStarted = startAudio(stream!);
    if (motionOk) startMotion();
    setStatus('Loading hand tracking…');
    landmarker ??= await createLandmarker();
    started = true;
    running = true;
    frameLoop();
    void keepAwake();
    btnStart.textContent = 'Pause';
    btnCalibrate.disabled = false;
    const heard = [audioStarted ? 'microphone' : '', motionOk ? 'motion sensor' : ''].filter(Boolean).join(' and ');
    setStatus(
      heard
        ? `Ready. Listening for taps with the ${heard}. Press "Place keyboard" to line the keys up, then Settings → Tune aim.`
        : 'No microphone or motion sensor allowed, so taps cannot be heard. Allow the microphone and reload.',
    );
  } catch (err) {
    setStatus(`Could not start: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    btnStart.disabled = false;
  }
}

btnStart.addEventListener('click', () => {
  if (!started) return void start();
  running = !running;
  btnStart.textContent = running ? 'Pause' : 'Resume';
  setStatus(running ? 'Typing on.' : 'Paused.');
});

const sideBySide = window.matchMedia('(orientation: landscape) and (max-height: 520px)');

/** Size the camera view to show the current part of the picture, unstretched, in the room there is. */
function fitStage(): void {
  view = keyboardView(calibrating || training !== null);
  const wrap = stage.parentElement!;
  const app = $('app');
  const vw = video.videoWidth || 4;
  const vh = video.videoHeight || 3;
  const aspect = (view.w * vw) / (view.h * vh);
  // Upright phone: the view takes what it needs, up to most of the screen, and the text gets the rest.
  const maxHeight = sideBySide.matches ? wrap.clientHeight : app.clientHeight * 0.5;
  const width = Math.min(wrap.clientWidth, maxHeight * aspect);
  stage.style.width = `${Math.floor(width)}px`;
  stage.style.height = `${Math.floor(width / aspect)}px`;
  // The video is larger than the view and shifted so only the chosen part shows.
  video.style.width = `${100 / view.w}%`;
  video.style.height = `${100 / view.h}%`;
  video.style.left = `${(-view.x / view.w) * 100}%`;
  video.style.top = `${(-view.y / view.h) * 100}%`;
}
video.addEventListener('resize', () => {
  fitStage();
  updateHomography();
});
new ResizeObserver(fitStage).observe($('app'));

// ---------- Placing the keyboard ----------

let calibrating = false;
let dragging = -1;

btnCalibrate.addEventListener('click', () => {
  calibrating = !calibrating;
  btnCalibrate.classList.toggle('active', calibrating);
  btnCalibrate.textContent = calibrating ? 'Done placing' : 'Place keyboard';
  setStatus(
    calibrating
      ? 'Drag markers 1–4 onto the corners of your keyboard (1 = Q corner, then clockwise). Typing is off meanwhile.'
      : 'Keyboard placed. The view now shows just the keyboard.',
  );
  if (!calibrating) {
    placed = true;
    save('desk-typing.quad', { quad });
  }
  fitStage();
});

/** Pointer position in raw camera coordinates (0..1), undoing the turned view. */
function pointerToCamera(e: PointerEvent): Pt {
  const r = canvas.getBoundingClientRect();
  let nx = (e.clientX - r.left) / r.width;
  let ny = (e.clientY - r.top) / r.height;
  if (settings.rotate) {
    nx = 1 - nx;
    ny = 1 - ny;
  }
  return { x: view.x + nx * view.w, y: view.y + ny * view.h };
}

canvas.addEventListener('pointerdown', (e) => {
  if (!calibrating) return;
  const p = pointerToCamera(e);
  const aspect = canvas.width / Math.max(canvas.height, 1);
  let best = -1;
  let bestD = 0.12;
  quad.forEach((q, i) => {
    const d = Math.hypot(q.x - p.x, (q.y - p.y) / aspect);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  });
  if (best < 0) return;
  dragging = best;
  canvas.setPointerCapture(e.pointerId);
});

canvas.addEventListener('pointermove', (e) => {
  if (dragging < 0) return;
  const p = pointerToCamera(e);
  // A corner may sit a little outside the picture if the sheet is partly out of frame.
  quad[dragging] = { x: Math.min(1.25, Math.max(-0.25, p.x)), y: Math.min(1.25, Math.max(-0.25, p.y)) };
  updateHomography();
});

const endDrag = () => {
  if (dragging < 0) return;
  dragging = -1;
  save('desk-typing.quad', { quad });
};
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);

// ---------- Drawing ----------

function resizeCanvas(): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

/** Text that reads the right way up even when the whole view is turned round. */
function label(text: string, x: number, y: number, size: number, colour: string): void {
  ctx.save();
  ctx.translate(x, y);
  if (settings.rotate) ctx.rotate(Math.PI);
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = colour;
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function draw(): void {
  requestAnimationFrame(draw);
  resizeCanvas();
  const now = performance.now();
  if (pending.length) resolveTaps(now);
  const W = canvas.width;
  const H = canvas.height;
  const px = (p: Pt): Pt => ({ x: ((p.x - view.x) / view.w) * W, y: ((p.y - view.y) / view.h) * H });
  ctx.clearRect(0, 0, W, H);

  if (toImage && !training) {
    const h = toImage;
    for (const key of KEYS) {
      const corners = [
        { x: key.x, y: key.y },
        { x: key.x + key.w, y: key.y },
        { x: key.x + key.w, y: key.y + 1 },
        { x: key.x, y: key.y + 1 },
      ].map((c) => px(applyHomography(h, c)));
      ctx.beginPath();
      corners.forEach((c, i) => (i ? ctx.lineTo(c.x, c.y) : ctx.moveTo(c.x, c.y)));
      ctx.closePath();
      const lit = flashKey && flashKey.id === key.id ? Math.max(0, 1 - (now - flashKey.t) / 300) : 0;
      ctx.fillStyle = lit ? `rgba(76,195,138,${0.2 + 0.6 * lit})` : 'rgba(10,14,20,0.28)';
      ctx.fill();
      ctx.lineWidth = Math.max(1, W / 700);
      ctx.strokeStyle = 'rgba(232,237,244,0.75)';
      ctx.stroke();
      const centre = px(applyHomography(h, { x: key.x + key.w / 2, y: key.y + 0.5 }));
      const size = Math.max(9, Math.hypot(corners[1]!.x - corners[0]!.x, corners[1]!.y - corners[0]!.y) / key.w * 0.42);
      label(key.label, centre.x, centre.y, key.id === 'space' ? size * 0.7 : size, 'rgba(255,255,255,0.92)');
    }
  }

  if (settings.showHands) {
    for (const hand of hands) {
      for (const tip of hand.tips) {
        const p = px(tip);
        ctx.beginPath();
        ctx.arc(p.x, p.y, Math.max(3, W / 160), 0, Math.PI * 2);
        ctx.fillStyle = '#f2c14e';
        ctx.fill();
      }
    }
  }

  if (lastMark && now - lastMark.t < 500) {
    const p = px(lastMark.at);
    const age = (now - lastMark.t) / 500;
    ctx.beginPath();
    ctx.arc(p.x, p.y, (W / 60) * (1 + age), 0, Math.PI * 2);
    ctx.lineWidth = Math.max(2, W / 300);
    ctx.strokeStyle = lastMark.hit ? `rgba(76,195,138,${1 - age})` : `rgba(240,90,90,${1 - age})`;
    ctx.stroke();
  }

  if (calibrating) {
    quad.forEach((q, i) => {
      const p = px(q);
      const r = Math.max(14, W / 34);
      // A ring with a dot, so the corner you are lining up stays visible; the number sits beside it.
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = dragging === i ? 'rgba(242,193,78,0.3)' : 'rgba(242,193,78,0.15)';
      ctx.fill();
      ctx.lineWidth = Math.max(2, W / 320);
      ctx.strokeStyle = '#f2c14e';
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p.x, p.y, Math.max(2, W / 320), 0, Math.PI * 2);
      ctx.fillStyle = '#f2c14e';
      ctx.fill();
      label(String(i + 1), p.x, p.y + (settings.rotate ? r * 0.55 : -r * 0.55), r * 0.7, '#f2c14e');
    });
  }

  if (!settingsPanel.hidden) updateMeters();
}

// ---------- Settings panel ----------

function updateMeters(): void {
  const bar = (id: string, level: number, det: SpikeDetector) => {
    const threshold = Math.max(det.options.floor, det.background * det.options.ratio);
    $(id).style.width = `${Math.min(100, (level / threshold) * 50)}%`;
  };
  $('meter-mic').style.width = `${Math.min(100, (micLevel / Math.max(micDetector.threshold, 1e-6)) * 50)}%`;
  bar('meter-motion', motionLevel, motionDetector);
}

function bindCheck(id: string, key: 'rotate' | 'backCamera' | 'showHands' | 'useMotion' | 'autocorrect', after?: () => void): void {
  const el = $<HTMLInputElement>(id);
  el.checked = settings[key];
  el.addEventListener('change', () => {
    settings[key] = el.checked;
    save('desk-typing.settings', settings);
    after?.();
  });
}

type RangeKey = 'tapRatio' | 'motionRatio' | 'minScore' | 'lagMs' | 'tipHeightMm';

function syncRange(id: string, outId: string, key: RangeKey): void {
  $<HTMLInputElement>(id).value = String(settings[key]);
  $(outId).textContent = String(settings[key]);
}

function bindRange(id: string, outId: string, key: RangeKey, after?: () => void): void {
  const el = $<HTMLInputElement>(id);
  const show = () => ($(outId).textContent = String(settings[key]));
  syncRange(id, outId, key);
  el.addEventListener('input', () => {
    settings[key] = Number(el.value);
    save('desk-typing.settings', settings);
    show();
    after?.();
  });
}

function applyRotate(): void {
  stage.classList.toggle('rotated', settings.rotate);
}

bindCheck('set-rotate', 'rotate', applyRotate);
/** List the phone's cameras in Settings (their names are only available once the camera is allowed). */
async function listCameras(): Promise<void> {
  const select = $<HTMLSelectElement>('set-camera');
  try {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput' && d.deviceId);
    select.replaceChildren(new Option('Automatic (front or back, as ticked above)', ''));
    cams.forEach((c, i) => select.append(new Option(c.label || `Camera ${i + 1}`, c.deviceId)));
    select.value = cams.some((c) => c.deviceId === settings.cameraId) ? settings.cameraId : '';
  } catch {
    // No list available: the front/back tick box still works.
  }
}
$<HTMLSelectElement>('set-camera').addEventListener('change', (e) => {
  settings.cameraId = (e.target as HTMLSelectElement).value;
  save('desk-typing.settings', settings);
  if (started) void showCamera(false).catch((err) => setStatus(`Could not switch camera: ${String(err)}`));
});
$('btn-settings').addEventListener('click', () => void listCameras());

bindCheck('set-back', 'backCamera', () => {
  if (started) void showCamera(false).catch((err) => setStatus(`Could not switch camera: ${String(err)}`));
});
bindCheck('set-hands', 'showHands');
bindCheck('set-autocorrect', 'autocorrect');
bindCheck('set-motion', 'useMotion');
bindRange('set-mic', 'out-mic', 'tapRatio', () => (micDetector.options.quietRatio = settings.tapRatio));
bindRange('set-motion-ratio', 'out-motion', 'motionRatio', () => (motionDetector.options.ratio = settings.motionRatio));
bindRange('set-score', 'out-score', 'minScore');
bindRange('set-lag', 'out-lag', 'lagMs');
bindRange('set-tip', 'out-tip', 'tipHeightMm');
$('btn-tune').addEventListener('click', () => {
  settingsPanel.hidden = true;
  startTuning();
});
applyRotate();

$('btn-settings').addEventListener('click', () => (settingsPanel.hidden = false));
$('btn-close-settings').addEventListener('click', () => (settingsPanel.hidden = true));

// ---------- Recording a sample for tuning ----------

let sampleFiles: SampleFiles | null = null;
let sampleTimer = 0;

function startSample(): void {
  settingsPanel.hidden = true;
  if (!started || !stream) return setStatus('Press Start first.');
  if (!running) btnStart.click();
  wordTaps = [];
  textState = { text: '', shift: false };
  renderText();
  sample.start(stream, {
    prompt: SAMPLE_PROMPT,
    video: { width: video.videoWidth, height: video.videoHeight },
    quad,
    placed,
    settings: { ...settings },
    camera,
  });
  $('prompt-text').textContent = SAMPLE_PROMPT;
  $('prompt').hidden = false;
  $('btn-redo-sentence').hidden = true;
  setStatus('Recording. Type the sentence above on the desk at a steady pace. Do not correct mistakes.');
  sampleTimer = window.setInterval(() => {
    const ms = performance.now() - sample.startedAt;
    $('prompt-time').textContent = `Recording ${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
    if (ms > SAMPLE_MAX_MS) void stopSample();
  }, 250);
}

async function stopSample(): Promise<void> {
  if (!sample.active) return;
  clearInterval(sampleTimer);
  $('prompt').hidden = true;
  setStatus('Saving the sample…');
  sampleFiles = await sample.stop({ typed: textState.text });
  const mb = (f: File | null) => (f ? `${(f.size / 1e6).toFixed(1)} MB` : 'not available on this browser');
  $('sample-sizes').textContent = `Video: ${mb(sampleFiles.video)}. Data: ${mb(sampleFiles.data)}.`;
  $('sample-title').textContent = 'Sample recorded';
  $('btn-sample-share').textContent = 'Share or save both files';
  $('btn-sample-video').hidden = false;
  $<HTMLButtonElement>('btn-sample-video').disabled = !sampleFiles.video;
  $('sample-done').hidden = false;
  setStatus('Sample recorded.');
}

// ---------- Training sessions: every tap labelled with the character it stood for ----------

let training: TrainingState | null = null;

function showTraining(): void {
  if (!training) return;
  const sentences = TRAINING_SETS[training.set % TRAINING_SETS.length]!;
  const text = sentences[training.sentence]!;
  const esc = (t: string) => t.replace(/ /g, '\u2423\u200b'); // visible space, and a place to wrap
  $('prompt-text').innerHTML =
    `<span class="done">${esc(text.slice(0, training.position))}</span>` +
    `<span class="next">${esc(text[training.position] ?? '')}</span>` +
    esc(text.slice(training.position + 1));
  $('prompt-time').textContent = `Sentence ${training.sentence + 1} of ${sentences.length}`;
}

function startTraining(): void {
  settingsPanel.hidden = true;
  if (!started) return setStatus('Press Start first.');
  if (!running) btnStart.click();
  const set = load('desk-typing.training', { next: 0 }).next;
  training = { set, sentence: 0, position: 0 };
  sample.start(null, {
    kind: 'training',
    set,
    sentences: TRAINING_SETS[set % TRAINING_SETS.length],
    video: { width: video.videoWidth, height: video.videoHeight },
    settings: { ...settings },
  });
  $('prompt').hidden = false;
  $('btn-redo-sentence').hidden = false;
  out.hidden = true;
  fitStage();
  showTraining();
  setStatus('Type each sentence as you would on a real keyboard. The highlighted letter moves on with every tap heard. If it gets out of step, press Redo sentence.');
}

/** A tap heard during training stands for the highlighted character. */
function trainingHeard(time: number): void {
  if (!training) return;
  const step = trainingTap(training);
  sample.label({ t: Math.round(time * 10) / 10, ch: step.label, s: training.sentence, i: training.position });
  training = step.state;
  if (step.finished) void stopTraining(true);
  else showTraining();
}

async function stopTraining(completed: boolean): Promise<void> {
  if (!training) return;
  const set = training.set;
  training = null;
  $('prompt').hidden = true;
  $('btn-redo-sentence').hidden = true;
  out.hidden = false;
  fitStage();
  if (completed) save('desk-typing.training', { next: set + 1 });
  sampleFiles = await sample.stop({ completed });
  $('sample-sizes').textContent = `Data: ${(sampleFiles.data.size / 1e6).toFixed(1)} MB. ${completed ? 'Session complete: the next one uses new sentences.' : 'Stopped early.'}`;
  // A training session has no video, so offer only the data file.
  $('sample-title').textContent = 'Training session saved';
  $('btn-sample-share').textContent = 'Share or save the data file';
  $('btn-sample-video').hidden = true;
  $('sample-done').hidden = false;
  setStatus('Training session saved.');
}

$('btn-training').addEventListener('click', startTraining);
$('btn-redo-sentence').addEventListener('click', () => {
  if (!training) return;
  sample.label({ redo: training.sentence });
  training = { ...training, position: 0 };
  showTraining();
});

$('btn-sample').addEventListener('click', startSample);
$('btn-stop-sample').addEventListener('click', () => void (training ? stopTraining(false) : stopSample()));
$('btn-sample-share').addEventListener('click', async () => {
  if (!sampleFiles) return;
  const files = [sampleFiles.video, sampleFiles.data].filter((f): f is File => !!f);
  if (!(await shareFiles(files))) $('sample-sizes').textContent = 'Sharing is not available here. Use the two download buttons instead.';
});
$('btn-sample-video').addEventListener('click', () => sampleFiles?.video && downloadFile(sampleFiles.video));
$('btn-sample-data').addEventListener('click', () => sampleFiles && downloadFile(sampleFiles.data));
$('btn-sample-close').addEventListener('click', () => ($('sample-done').hidden = true));

$('btn-clear').addEventListener('click', () => {
  wordTaps = [];
  textState = { text: '', shift: false };
  renderText();
});

$('btn-copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(textState.text);
    setStatus('Copied.');
  } catch {
    setStatus('Could not copy. Select the text above and copy it by hand.');
  }
});

/** A steady readout of what the camera is managing, so problems show before you type. */
setInterval(() => {
  if (!started) return;
  const seen = hands.length === 1 ? '1 hand' : `${hands.length} hands`;
  const angle = camera
    ? `camera angle ${camera.elevationDeg.toFixed(0)}°${camera.elevationDeg < 20 ? ' (low: raise the phone or move the keyboard closer)' : ''}`
    : 'camera angle unknown';
  hudEl.textContent = `${seen} · ${fps.toFixed(0)} pictures/s · ${angle}`;
}, 500);

renderText();
fitStage();
draw();

// A handle for trying things from the browser console (and for automated checks).
Object.assign(window, {
  deskTyping: {
    tap: () => onTrigger(performance.now(), 'test'),
    type: (id: string, spot: Pt | null) => {
      const fixed = typeKey(id, spot);
      renderText();
      return fixed;
    },
    tune: startTuning,
    state: () => ({ running, fps, hands, camera, tipHeightMm: settings.tipHeightMm, text: textState.text, pending: pending.length, micLevel, motionLevel, micThreshold: micDetector.threshold }),
  },
});
