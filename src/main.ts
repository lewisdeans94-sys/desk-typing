import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { FeatureTracker, LAST_OFFSET_MS, type Hand } from './features';
import { KeyModel, type ModelFile } from './model';
import { downloadFile, SAMPLE_MAX_MS, SAMPLE_PROMPT, SampleRecorder, shareFiles, type SampleFiles } from './sample';
import { buildLexicon, evidence, SENTENCE_DEFAULTS, SentenceDecoder } from './sentence';
import { TRAINING_SETS, trainingTap, type TrainingState } from './training';
import { OnsetDetector, recentPeak } from './triggers';

// ---------- Settings ----------

interface Settings {
  rotate: boolean;
  backCamera: boolean;
  /** With the back camera: prefer the ultra-wide lens, to fit both hands from close above. */
  wide: boolean;
  /** A specific camera picked in Settings (its device id), or '' to choose by front/back. */
  cameraId: string;
  showHands: boolean;
  /** Draw the whole app upside down, for a phone lying flat with its top towards the typist. */
  flipScreen: boolean;
  /** Show the whole camera picture rather than only the part with hands in it. */
  showWhole: boolean;
  /** Microphone sensitivity: how many times the room's quiet level a tap must reach. */
  tapRatio: number;
}

const DEFAULTS: Settings = { rotate: true, backCamera: false, wide: true, cameraId: '', showHands: true, flipScreen: false, showWhole: false, tapRatio: 6 };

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
const saveSettings = () => save('desk-typing.settings', settings);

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
const settingsPanel = $('settings');

const setStatus = (text: string) => (statusEl.textContent = text);
const here = (path: string) => new URL(path, document.baseURI).href;

// ---------- The trained model and the predictive decoder ----------

let model: KeyModel | null = null;
let decoder: SentenceDecoder | null = null;
/** What went wrong loading either, shown in place of typing. */
let loadProblem = '';

let lexiconText: Promise<string> | null = null;

/** Load the model for the camera in use: one trained from in front, one from overhead. */
async function loadBrain(): Promise<void> {
  loadProblem = '';
  try {
    lexiconText ??= fetch(here('./words-en.txt')).then((r) => (r.ok ? r.text() : Promise.reject(new Error('word list missing'))));
    let res = await fetch(here(settings.backCamera ? './model-overhead.json' : './model.json'));
    if (!res.ok) res = await fetch(here('./model.json'));
    if (!res.ok) throw new Error('model missing');
    const file = (await res.json()) as ModelFile;
    const words = buildLexicon(await lexiconText);
    model = new KeyModel(file);
    decoder = new SentenceDecoder(words, { ...SENTENCE_DEFAULTS, ...file.decoder });
    const taps = file.taps ? `${file.taps.toLocaleString()} taps` : 'an unknown number of taps';
    $('model-info').textContent = `Current model: trained on ${taps}${file.view ? `, ${file.view} camera view` : ''}. It only suits that camera position.`;
  } catch (err) {
    lexiconText = null;
    loadProblem = `Could not load the typing model (${err instanceof Error ? err.message : String(err)}). Reload to try again.`;
    setStatus(loadProblem);
  }
}
let brainReady = loadBrain();

// ---------- Typed text ----------

/** Text that is settled. The decoder holds the line still being worked out. */
let settled = '';
/** Once the live line is this many taps long it is settled at the next word break. */
const SETTLE_AFTER_TAPS = 70;

function renderText(): void {
  // Finished words read as normal text; the word still being typed is shown fainter, as a guess.
  const live = decoder?.text() ?? '';
  const cut = live.lastIndexOf(' ') + 1;
  $('out-done').textContent = settled + live.slice(0, cut);
  $('out-word').textContent = live.slice(cut);
  out.scrollTop = out.scrollHeight;
  $('page').scrollTop = $('page').scrollHeight;
}

function settleLine(suffix = ''): void {
  settled += (decoder?.text() ?? '') + suffix;
  decoder?.clear();
}

function fullText(): string {
  return settled + (decoder?.text() ?? '');
}

// ---------- Hand tracking ----------

let landmarker: HandLandmarker | null = null;
const tracker = new FeatureTracker();
const sample = new SampleRecorder();
let hands: readonly Hand[] = [];
let running = false;
let fps = 0;
let lastFrameAt = 0;
let lastVideoTime = -1;
let lastHandsAt = -Infinity;

async function createLandmarker(): Promise<HandLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(here('./wasm'));
  const options = (delegate: 'GPU' | 'CPU') => ({
    baseOptions: { modelAssetPath: here('./models/hand_landmarker.task'), delegate },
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
  const result = landmarker.detectForVideo(video, clock);
  hands = result.landmarks;
  tracker.push(now, hands);
  if (hands.length) {
    lastHandsAt = now;
    followHands(hands);
  }
  if (sample.active) {
    const sides = result.handedness.map((h) => h[0]?.categoryName ?? '');
    sample.frame(now, video.currentTime, hands, hands.map((_, i) => i), sides);
  }
  if (lastFrameAt) fps += (1000 / (clock - lastFrameAt) - fps) * 0.1;
  lastFrameAt = clock;
  resolveTaps(clock);
}

function frameLoop(_now?: number, meta?: { presentationTime?: number }): void {
  processFrame(meta?.presentationTime);
  if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(frameLoop);
  else requestAnimationFrame(frameLoop);
}

// ---------- Taps ----------

/** Wait until the pictures after a tap are in before deciding it (the last one, plus half a picture). */
const DECIDE_AFTER_MS = LAST_OFFSET_MS + 20;
const micDetector = new OnsetDetector({ rise: 3, quietRatio: settings.tapRatio, floor: 0.0003, refractoryMs: 70 });
let micLevel = 0;
const pending: number[] = [];

function onTap(time: number, source: string): void {
  const used = running;
  sample.trigger(time, source, used);
  if (!used) return;
  stage.classList.add('heard');
  setTimeout(() => stage.classList.remove('heard'), 90);
  if (training) return trainingHeard(time);
  pending.push(time);
}

/** Decide each heard tap once the camera has caught up with it. */
function resolveTaps(now: number): void {
  while (pending.length) {
    const time = pending[0]!;
    if (tracker.newest < time + DECIDE_AFTER_MS && now - time < 500) return;
    pending.shift();
    if (!model || !decoder) {
      setStatus(loadProblem || 'Still loading the typing model…');
      continue;
    }
    const inputs = tracker.features(time);
    if (!inputs.some(Number.isFinite)) {
      setStatus('Heard a tap, but could not see your hands.');
      sample.tap({ t: time, why: 'no hands' });
      continue;
    }
    const probs = model.probabilities(inputs);
    decoder.push(evidence(probs));
    if (decoder.length >= SETTLE_AFTER_TAPS && decoder.text().endsWith(' ')) settleLine();
    renderText();
    const top = Object.entries(probs)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3);
    setStatus(top.map(([c, p]) => `${c === ' ' ? 'space' : c} ${Math.round(p * 100)}%`).join('  ·  '));
    sample.tap({ t: time, top: top.map(([c, p]) => [c, Math.round(p * 1000) / 1000]) });
  }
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
  const band = audio.createBiquadFilter();
  band.type = 'lowpass';
  band.frequency.value = 400;
  const silent = audio.createGain();
  silent.gain.value = 0; // Safari only runs nodes that lead to the output
  source.connect(lowCut).connect(band);

  const heard = (level: number, time: number) => {
    micLevel = level;
    sample.mic(time, level);
    if (micDetector.push(level, time)) onTap(time, 'mic');
  };

  const pollAnalyser = () => {
    // Older browsers: sample the sound from the page. Scan everything since the last look, because
    // the page stalls for a few tens of milliseconds whenever it processes a camera picture.
    const analyser = audio.createAnalyser();
    analyser.fftSize = 2048;
    band.connect(analyser).connect(silent).connect(audio.destination);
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

  // Coming back to the page: wake the sound up again if the phone suspended it.
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') void audio.resume();
  });

  if (!audio.audioWorklet) {
    pollAnalyser();
    return true;
  }
  audio.audioWorklet
    .addModule(here('./tap-worklet.js'))
    .then(() => {
      const meter = new AudioWorkletNode(audio, 'tap-meter', { numberOfOutputs: 1 });
      band.connect(meter).connect(silent).connect(audio.destination);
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
    })
    .catch(pollAnalyser);
  return true;
}

// ---------- Camera ----------

let stream: MediaStream | null = null;

async function openCamera(withAudio: boolean): Promise<MediaStream> {
  const videoWants: MediaTrackConstraints = {
    ...(settings.cameraId ? { deviceId: { exact: settings.cameraId } } : { facingMode: settings.backCamera ? 'environment' : 'user' }),
    // 4:3 uses the whole sensor, so the camera sees more of the desk than the 16:9 video crop.
    ...VIDEO_SIZE,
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
      saveSettings();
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
  await widen();
  video.srcObject = stream;
  await video.play();
  cameraName = stream.getVideoTracks()[0]?.label ?? '';
}

let cameraName = '';
const VIDEO_SIZE = { width: { ideal: 1280 }, height: { ideal: 960 } };

/**
 * Swap the back camera for its ultra-wide lens when asked to. Phones list their lenses as separate
 * cameras, but only name them once the camera is allowed, so this runs after the first open.
 * Failing that, zoom the camera out as far as it goes. Any failure leaves the camera as it was.
 */
async function widen(): Promise<void> {
  if (!stream || !settings.wide || !settings.backCamera || settings.cameraId) return;
  const track = stream.getVideoTracks()[0];
  if (!track) return;
  try {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const ultra = cams.find((d) => /ultra/i.test(d.label) && !/front/i.test(d.label));
    if (ultra && track.getSettings().deviceId !== ultra.deviceId) {
      track.stop(); // a phone runs one camera at a time
      stream.removeTrack(track);
      let wide: MediaStream;
      try {
        wide = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: ultra.deviceId }, ...VIDEO_SIZE } });
      } catch {
        wide = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', ...VIDEO_SIZE } });
      }
      stream.addTrack(wide.getVideoTracks()[0]!);
      return;
    }
    const zoom = (track.getCapabilities?.() as { zoom?: { min: number } } | undefined)?.zoom;
    if (!ultra && zoom && zoom.min < 1) await track.applyConstraints({ advanced: [{ zoom: zoom.min } as MediaTrackConstraintSet] });
  } catch {
    // Keep whatever camera is open.
  }
}

async function keepAwake(): Promise<void> {
  try {
    const nav = navigator as Navigator & { wakeLock?: { request(type: 'screen'): Promise<unknown> } };
    await nav.wakeLock?.request('screen');
  } catch {
    // Not available: the screen may dim, nothing else breaks.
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
    setStatus('Opening the camera…');
    await showCamera(true);
    const hearing = startAudio(stream!);
    setStatus('Loading hand tracking…');
    landmarker ??= await createLandmarker();
    await brainReady;
    started = true;
    running = true;
    frameLoop();
    void keepAwake();
    btnStart.textContent = 'Pause';
    if (loadProblem) setStatus(loadProblem);
    else if (!hearing) setStatus('The microphone is not allowed, so taps cannot be heard. Allow it and reload.');
    else setStatus('Ready. Rest your fingers on an imaginary home row and type.');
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

// ---------- The camera view: just the part with hands in it ----------

/** The part of the camera picture shown on screen, in picture coordinates (0..1). */
interface View {
  x: number;
  y: number;
  w: number;
  h: number;
}
const FULL_VIEW: View = { x: 0, y: 0, w: 1, h: 1 };
let view: View = FULL_VIEW;
/** A box around the hands, eased so the view does not jitter. */
let handBox: View | null = null;

function followHands(seen: readonly Hand[]): void {
  let x0 = 1;
  let y0 = 1;
  let x1 = 0;
  let y1 = 0;
  for (const h of seen) {
    for (const p of h) {
      x0 = Math.min(x0, p.x);
      y0 = Math.min(y0, p.y);
      x1 = Math.max(x1, p.x);
      y1 = Math.max(y1, p.y);
    }
  }
  // Room around the hands, and never a sliver: at least a third of the picture each way.
  const padX = Math.max((x1 - x0) * 0.18, (0.34 - (x1 - x0)) / 2);
  const padY = Math.max((y1 - y0) * 0.3, (0.3 - (y1 - y0)) / 2);
  const target = { x: Math.max(0, x0 - padX), y: Math.max(0, y0 - padY), w: 0, h: 0 };
  target.w = Math.min(1, x1 + padX) - target.x;
  target.h = Math.min(1, y1 + padY) - target.y;
  const ease = (a: number, b: number) => a + (b - a) * 0.04;
  handBox = handBox
    ? { x: ease(handBox.x, target.x), y: ease(handBox.y, target.y), w: ease(handBox.w, target.w), h: ease(handBox.h, target.h) }
    : target;
}

const sideBySide = window.matchMedia('(orientation: landscape) and (max-height: 520px)');

/** Size the camera view to show the current part of the picture, unstretched, in the room there is. */
function fitStage(): void {
  if (performance.now() - lastHandsAt > 3000) handBox = null;
  view = settings.showWhole || !handBox ? FULL_VIEW : handBox;
  const wrap = stage.parentElement!;
  const vw = video.videoWidth || 4;
  const vh = video.videoHeight || 3;
  const aspect = (view.w * vw) / (view.h * vh);
  const maxHeight = sideBySide.matches ? $('camera').clientHeight - 50 : $('app').clientHeight * 0.38;
  const width = Math.min(wrap.clientWidth, Math.max(60, maxHeight) * aspect);
  stage.style.width = `${Math.floor(width)}px`;
  stage.style.height = `${Math.floor(width / aspect)}px`;
  // The video is larger than the view and shifted so only the chosen part shows.
  video.style.width = `${100 / view.w}%`;
  video.style.height = `${100 / view.h}%`;
  video.style.left = `${(-view.x / view.w) * 100}%`;
  video.style.top = `${(-view.y / view.h) * 100}%`;
}
video.addEventListener('resize', fitStage);
new ResizeObserver(fitStage).observe($('app'));
setInterval(fitStage, 200);

function draw(): void {
  requestAnimationFrame(draw);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(canvas.clientWidth * dpr);
  const H = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  if (pending.length) resolveTaps(performance.now());
  ctx.clearRect(0, 0, W, H);
  if (settings.showHands) {
    ctx.fillStyle = '#2f6fed';
    for (const hand of hands) {
      for (const tip of [4, 8, 12, 16, 20]) {
        const p = hand[tip]!;
        ctx.beginPath();
        ctx.arc(((p.x - view.x) / view.w) * W, ((p.y - view.y) / view.h) * H, Math.max(3, W / 110), 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  if (!settingsPanel.hidden) {
    $('meter-mic').style.width = `${Math.min(100, (micLevel / Math.max(micDetector.threshold, 1e-6)) * 50)}%`;
  }
}

/** A steady readout of what the camera is managing, so problems show before you type. */
setInterval(() => {
  if (!started) return;
  hudEl.textContent = `${hands.length === 1 ? '1 hand' : `${hands.length} hands`} seen  ·  ${fps.toFixed(0)} pictures a second${cameraName ? `  ·  ${cameraName}` : ''}`;
}, 500);

// ---------- Buttons ----------

$('btn-undo').addEventListener('click', () => {
  if (decoder?.length) decoder.pop();
  else settled = settled.slice(0, -1);
  renderText();
});
$('btn-newline').addEventListener('click', () => {
  settleLine('\n');
  renderText();
});
$('btn-clear').addEventListener('click', () => {
  settled = '';
  decoder?.clear();
  renderText();
});
$('btn-copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(fullText());
    setStatus('Copied.');
  } catch {
    setStatus('Could not copy. Select the text and copy it by hand.');
  }
});

// ---------- Settings ----------

function bindCheck(id: string, key: 'rotate' | 'backCamera' | 'wide' | 'showHands' | 'showWhole' | 'flipScreen', after?: () => void): void {
  const el = $<HTMLInputElement>(id);
  el.checked = settings[key];
  el.addEventListener('change', () => {
    settings[key] = el.checked;
    saveSettings();
    after?.();
  });
}

const switchCamera = () => {
  if (started) void showCamera(false).catch((err) => setStatus(`Could not switch camera: ${String(err)}`));
};
const applyRotate = () => stage.classList.toggle('rotated', settings.rotate);

/** List the phone's cameras (their names are only available once the camera is allowed). */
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
  saveSettings();
  switchCamera();
});

const applyFlip = () => $('app').classList.toggle('flipped', settings.flipScreen);
bindCheck('set-rotate', 'rotate', applyRotate);
bindCheck('set-flip', 'flipScreen', applyFlip);
applyFlip();
bindCheck('set-back', 'backCamera', () => {
  switchCamera();
  // The front and overhead views need different models; the line being typed starts afresh.
  settleLine();
  brainReady = loadBrain().then(renderText);
});
bindCheck('set-wide', 'wide', switchCamera);
bindCheck('set-hands', 'showHands');
bindCheck('set-whole', 'showWhole', fitStage);
applyRotate();

const micRange = $<HTMLInputElement>('set-mic');
micRange.value = String(settings.tapRatio);
$('out-mic').textContent = String(settings.tapRatio);
micRange.addEventListener('input', () => {
  settings.tapRatio = Number(micRange.value);
  micDetector.options.quietRatio = settings.tapRatio;
  $('out-mic').textContent = micRange.value;
  saveSettings();
});

$('btn-settings').addEventListener('click', () => {
  settingsPanel.hidden = false;
  void listCameras();
});
$('btn-close-settings').addEventListener('click', () => (settingsPanel.hidden = true));

// ---------- Saving a recording ----------

let sampleFiles: SampleFiles | null = null;

function showSaved(title: string, note: string, files: SampleFiles): void {
  sampleFiles = files;
  $('sample-title').textContent = title;
  $('sample-sizes').textContent = note;
  $('btn-sample-share').textContent = files.video ? 'Share or save both files' : 'Share or save the data file';
  $('btn-sample-video').hidden = !files.video;
  $('sample-done').hidden = false;
}

$('btn-sample-share').addEventListener('click', async () => {
  if (!sampleFiles) return;
  const files = [sampleFiles.video, sampleFiles.data].filter((f): f is File => !!f);
  if (!(await shareFiles(files))) $('sample-sizes').textContent = 'Sharing is not available here. Use the download buttons instead.';
});
$('btn-sample-video').addEventListener('click', () => sampleFiles?.video && downloadFile(sampleFiles.video));
$('btn-sample-data').addEventListener('click', () => sampleFiles && downloadFile(sampleFiles.data));
$('btn-sample-close').addEventListener('click', () => ($('sample-done').hidden = true));

const megabytes = (f: File | null) => (f ? `${(f.size / 1e6).toFixed(1)} MB` : 'not available on this browser');

function showPrompt(on: boolean, redo = false): void {
  $('prompt').hidden = !on;
  $('btn-redo-sentence').hidden = !redo;
  out.hidden = on && redo; // training has no typed text to show
}

/** Which camera is in use and what the phone offers, saved with every recording. */
async function cameraDetails(): Promise<Record<string, unknown>> {
  const track = stream?.getVideoTracks()[0];
  let listed: string[] = [];
  try {
    listed = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput').map((d) => d.label);
  } catch {
    // leave the list empty
  }
  return { label: track?.label ?? '', listed, settings: track?.getSettings?.() ?? {}, capabilities: track?.getCapabilities?.() ?? {} };
}

// ---------- Recording a video sample ----------

let sampleTimer = 0;

function startSample(): void {
  settingsPanel.hidden = true;
  if (!started || !stream) return void setStatus('Press Start first.');
  if (!running) btnStart.click();
  settled = '';
  decoder?.clear();
  renderText();
  sample.start(stream, { kind: 'sample', prompt: SAMPLE_PROMPT, video: { width: video.videoWidth, height: video.videoHeight }, settings: { ...settings } });
  void cameraDetails().then((camera) => sample.note({ camera }));
  $('prompt-text').textContent = SAMPLE_PROMPT;
  showPrompt(true);
  setStatus('Recording. Type the sentence above at a steady pace.');
  sampleTimer = window.setInterval(() => {
    const ms = performance.now() - sample.startedAt;
    $('prompt-time').textContent = `Recording ${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
    if (ms > SAMPLE_MAX_MS) void stopSample();
  }, 250);
}

async function stopSample(): Promise<void> {
  if (!sample.active) return;
  clearInterval(sampleTimer);
  showPrompt(false);
  setStatus('Saving the sample…');
  const files = await sample.stop({ typed: fullText() });
  showSaved('Sample recorded', `Video: ${megabytes(files.video)}. Data: ${megabytes(files.data)}.`, files);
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
  if (!started) return void setStatus('Press Start first.');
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
  void cameraDetails().then((camera) => sample.note({ camera }));
  showPrompt(true, true);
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
  showPrompt(false);
  if (completed) save('desk-typing.training', { next: set + 1 });
  const files = await sample.stop({ completed });
  showSaved(
    'Training session saved',
    `Data: ${megabytes(files.data)}. ${completed ? 'Session complete: the next one uses new sentences.' : 'Stopped early, so the next session repeats these sentences.'}`,
    files,
  );
  setStatus('Training session saved.');
}

$('btn-training').addEventListener('click', startTraining);
$('btn-sample').addEventListener('click', startSample);
$('btn-redo-sentence').addEventListener('click', () => {
  if (!training) return;
  sample.label({ redo: training.sentence });
  training = { ...training, position: 0 };
  showTraining();
});
$('btn-stop-sample').addEventListener('click', () => void (training ? stopTraining(false) : stopSample()));

renderText();
fitStage();
draw();

// A handle for trying things from the browser console (and for automated checks).
Object.assign(window, {
  deskTyping: {
    tap: () => onTap(performance.now(), 'test'),
    state: () => ({ running, fps, hands: hands.length, text: fullText(), pending: pending.length, micLevel, ready: !!model && !!decoder }),
  },
});
