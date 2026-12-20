// Records a sample of real use for tuning: the camera video with sound, plus a log of everything
// the app measured and decided (hand landmarks per picture, microphone and motion levels, heard
// taps, chosen keys). Nothing leaves the phone unless the user saves or shares the two files.

interface Landmark {
  x: number;
  y: number;
  z: number;
}

const round = (v: number, places = 4): number => {
  const m = 10 ** places;
  return Math.round(v * m) / m;
};

export const SAMPLE_PROMPT = 'the quick brown fox jumps over the lazy dog pack my box with five dozen liquor jugs';
export const SAMPLE_MAX_MS = 120_000;

export interface SampleFiles {
  video: File | null;
  data: File;
}

export class SampleRecorder {
  active = false;
  startedAt = 0;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private log: Record<string, unknown> & {
    frames: unknown[];
    mic: number[];
    motion: number[];
    triggers: unknown[];
    taps: unknown[];
    labels: unknown[];
  } = { frames: [], mic: [], motion: [], triggers: [], taps: [], labels: [] };

  /** Start recording. `meta` is whatever describes the set-up (settings, keyboard outline…). */
  start(stream: MediaStream | null, meta: Record<string, unknown>): void {
    this.chunks = [];
    this.startedAt = performance.now();
    this.log = {
      version: 1,
      userAgent: navigator.userAgent,
      recordingStartedAt: round(this.startedAt, 1),
      ...meta,
      frames: [],
      mic: [],
      motion: [],
      triggers: [],
      taps: [],
      labels: [],
    };
    this.recorder = null;
    // No stream means a log-only session (training): long videos are too large to share.
    if (stream && typeof MediaRecorder !== 'undefined') {
      const type = ['video/mp4', 'video/webm;codecs=vp8,opus', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
      try {
        this.recorder = new MediaRecorder(stream, { ...(type ? { mimeType: type } : {}), videoBitsPerSecond: 2_500_000 });
        this.recorder.ondataavailable = (e) => {
          if (e.data.size) this.chunks.push(e.data);
        };
        this.recorder.start(1000);
      } catch {
        this.recorder = null; // the log alone is still useful
      }
    }
    this.active = true;
  }

  /** One camera picture: its time, the video's own clock, and every landmark of every hand. */
  frame(t: number, videoTime: number, hands: readonly (readonly Landmark[])[], ids: readonly number[], sides: readonly string[]): void {
    if (!this.active) return;
    this.log.frames.push({
      t: round(t, 1),
      vt: round(videoTime, 3),
      hands: hands.map((lm, i) => ({
        id: ids[i] ?? 0,
        side: sides[i] ?? '',
        lm: lm.flatMap((p) => [round(p.x), round(p.y), round(p.z)]),
      })),
    });
  }

  mic(t: number, level: number): void {
    if (this.active) this.log.mic.push(round(t, 1), round(level, 5));
  }

  motion(t: number, x: number, y: number, z: number): void {
    if (this.active) this.log.motion.push(round(t, 1), round(x, 3), round(y, 3), round(z, 3));
  }

  trigger(t: number, source: string, used: boolean): void {
    if (this.active) this.log.triggers.push({ t: round(t, 1), source, used });
  }

  /** Add details to the recording's header (anything known only after it has started). */
  note(extra: Record<string, unknown>): void {
    if (this.active) Object.assign(this.log, extra);
  }

  /** Training: a tap and the character it stood for, or a note that a sentence was redone. */
  label(entry: Record<string, unknown>): void {
    if (this.active) this.log.labels.push(entry);
  }

  tap(entry: Record<string, unknown>): void {
    if (this.active) this.log.taps.push(entry);
  }

  async stop(extra: Record<string, unknown>): Promise<SampleFiles> {
    this.active = false;
    const rec = this.recorder;
    if (rec && rec.state !== 'inactive') {
      await new Promise<void>((resolve) => {
        rec.onstop = () => resolve();
        rec.stop();
      });
    }
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    const type = rec?.mimeType || 'video/mp4';
    const video = this.chunks.length
      ? new File(this.chunks, `desk-typing-${stamp}.${type.includes('webm') ? 'webm' : 'mp4'}`, { type: type.split(';')[0]! })
      : null;
    this.chunks = [];
    Object.assign(this.log, extra, { recordingMs: round(performance.now() - this.startedAt, 0) });
    const data = new File([JSON.stringify(this.log)], `desk-typing-${stamp}.json`, { type: 'application/json' });
    return { video, data };
  }
}

/** Hand the files to the phone's share sheet (Save to Files, AirDrop…). False if that is not possible. */
export async function shareFiles(files: File[]): Promise<boolean> {
  const nav = navigator as Navigator & { canShare?: (data: { files: File[] }) => boolean };
  if (!nav.canShare?.({ files }) || !nav.share) return false;
  try {
    await nav.share({ files });
    return true;
  } catch (err) {
    // Closing the share sheet is not a failure worth a fallback.
    return err instanceof DOMException && err.name === 'AbortError';
  }
}

export function downloadFile(file: File): void {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}
