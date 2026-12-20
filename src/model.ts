// Runs the trained key model: a small ensemble of neural nets whose weights are stored as 8-bit
// integers with one scale per layer (see tools/train.py, which writes the file).

export interface ModelLayer {
  rows: number;
  cols: number;
  scale: number;
  /** base64 of rows x cols int8 weights, one row per output unit. */
  w: string;
  /** base64 of float32 biases. */
  b: string;
}

export interface ModelFile {
  version: number;
  classes: string[];
  inputs: number;
  median: string;
  mean: string;
  scale: string;
  nets: { layers: ModelLayer[] }[];
  decoder?: { priorWeight: number; unknownZipf: number; unknownPerLetter: number; emptyWord: number };
  view?: string;
  taps?: number;
}

function bytes(base64: string): Uint8Array {
  const text = atob(base64);
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}
const floats = (base64: string): Float32Array => new Float32Array(bytes(base64).buffer);

interface Layer {
  rows: number;
  cols: number;
  scale: number;
  w: Int8Array;
  b: Float32Array;
}

export class KeyModel {
  readonly classes: string[];
  private readonly median: Float32Array;
  private readonly mean: Float32Array;
  private readonly scale: Float32Array;
  private readonly nets: Layer[][];

  constructor(readonly file: ModelFile) {
    this.classes = file.classes;
    this.median = floats(file.median);
    this.mean = floats(file.mean);
    this.scale = floats(file.scale);
    this.nets = file.nets.map((net) =>
      net.layers.map((l) => ({ rows: l.rows, cols: l.cols, scale: l.scale, w: new Int8Array(bytes(l.w).buffer), b: floats(l.b) })),
    );
  }

  /** Probability of each class for one tap's inputs (NaN inputs are filled with typical values). */
  predict(features: ArrayLike<number>): Float64Array {
    const n = this.median.length;
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = features[i]!;
      x[i] = ((Number.isFinite(v) ? v : this.median[i]!) - this.mean[i]!) / this.scale[i]!;
    }
    const total = new Float64Array(this.classes.length);
    for (const net of this.nets) {
      let a = x;
      net.forEach((layer, depth) => {
        const next = new Float64Array(layer.rows);
        for (let r = 0; r < layer.rows; r++) {
          let sum = 0;
          const base = r * layer.cols;
          for (let c = 0; c < layer.cols; c++) sum += layer.w[base + c]! * a[c]!;
          sum = sum * layer.scale + layer.b[r]!;
          next[r] = depth < net.length - 1 ? Math.max(sum, 0) : sum;
        }
        a = next;
      });
      let max = -Infinity;
      for (const v of a) if (v > max) max = v;
      let norm = 0;
      for (let i = 0; i < a.length; i++) norm += a[i] = Math.exp(a[i]! - max);
      for (let i = 0; i < a.length; i++) total[i]! += a[i]! / norm / this.nets.length;
    }
    return total;
  }

  /** The same, keyed by class label, for the sentence decoder. */
  probabilities(features: ArrayLike<number>): Record<string, number> {
    const p = this.predict(features);
    const out: Record<string, number> = {};
    this.classes.forEach((c, i) => (out[c] = p[i]!));
    return out;
  }
}
