// Predictive decoding of a whole line. Every tap is a spread of likely keys (letters and space),
// and the line is reread from scratch each time a tap arrives: the best split into words and
// spaces, with each word chosen as the dictionary word that best explains its taps. So taps need
// not be exact, and earlier words can change as later taps make the intent clearer.

export interface Lexicon {
  /** Words of each length, with the natural log of their share of everyday English. */
  byLength: Map<number, { word: string; logp: number }[]>;
}

/** Build a lexicon from lines of "word zipf" (zipf = log10 of occurrences per billion words). */
export function buildLexicon(text: string): Lexicon {
  const byLength: Lexicon['byLength'] = new Map();
  for (const line of text.split('\n')) {
    const [word, zipf] = line.split(' ');
    if (!word || !zipf) continue;
    const entry = { word, logp: (Number(zipf) - 9) * Math.LN10 };
    const list = byLength.get(word.length);
    if (list) list.push(entry);
    else byLength.set(word.length, [entry]);
  }
  return { byLength };
}

export const LETTERS = 'abcdefghijklmnopqrstuvwxyz';
const MAX_WORD = 14;
const FLOOR = Math.log(1e-4);

/** One tap as the model saw it: log-probability of each letter (a..z) and of the space bar. */
export interface TapEvidence {
  letters: Float64Array;
  space: number;
}

/** Turn model probabilities by class label ('a'..'z', ' ') into tap evidence. */
export function evidence(probs: Readonly<Record<string, number>>): TapEvidence {
  const letters = new Float64Array(26);
  for (let i = 0; i < 26; i++) letters[i] = Math.max(FLOOR, Math.log(Math.max(probs[LETTERS[i]!] ?? 0, 1e-12)));
  return { letters, space: Math.max(FLOOR, Math.log(Math.max(probs[' '] ?? 0, 1e-12))) };
}

interface Indexed {
  /** Letter indices of every word of this length, flattened row by row. */
  codes: Uint8Array;
  logp: Float64Array;
  words: string[];
}

export interface SentenceOptions {
  /** Weight of word frequency against the taps. */
  priorWeight: number;
  /** Zipf frequency granted to letters that spell no known word… */
  unknownZipf: number;
  /** …less this much per letter (log units): long strings of non-words must earn their place. */
  unknownPerLetter: number;
  /** Cost (log units) of a space with no word before it: a stray tap read as a space. */
  emptyWord: number;
}

export const SENTENCE_DEFAULTS: SentenceOptions = { priorWeight: 1, unknownZipf: 0.5, unknownPerLetter: 1.5, emptyWord: Math.log(1e-3) };

interface Segment {
  word: string;
  score: number;
}

/**
 * Decodes one line incrementally. `push` adds a tap and `text` gives the current best reading.
 * The best word for each stretch of taps never changes once those taps are in, so it is cached and
 * a new tap only costs the stretches that end at it.
 */
export class SentenceDecoder {
  private readonly byLength = new Map<number, Indexed>();
  private taps: TapEvidence[] = [];
  /** segments[end][length - 1]: best word for the taps (end - length .. end). */
  private segments: Segment[][] = [];

  constructor(lexicon: Lexicon, private readonly options: SentenceOptions = SENTENCE_DEFAULTS) {
    for (const [n, entries] of lexicon.byLength) {
      if (n > MAX_WORD) continue;
      const codes = new Uint8Array(entries.length * n);
      const logp = new Float64Array(entries.length);
      entries.forEach((e, w) => {
        logp[w] = e.logp;
        for (let i = 0; i < n; i++) codes[w * n + i] = e.word.charCodeAt(i) - 97;
      });
      this.byLength.set(n, { codes, logp, words: entries.map((e) => e.word) });
    }
  }

  get length(): number {
    return this.taps.length;
  }

  clear(): void {
    this.taps = [];
    this.segments = [];
  }

  /** Forget the last `count` taps (for an undo). */
  pop(count = 1): void {
    this.taps.length = Math.max(0, this.taps.length - count);
    this.segments.length = this.taps.length;
  }

  push(tap: TapEvidence): void {
    this.taps.push(tap);
    const end = this.taps.length;
    const row: Segment[] = [];
    for (let m = 1; m <= Math.min(MAX_WORD, end); m++) row.push(this.bestWord(end - m, m));
    this.segments.push(row);
  }

  private bestWord(start: number, m: number): Segment {
    const { priorWeight, unknownZipf, unknownPerLetter } = this.options;
    // The letters as tapped compete as a very rare word, so names and slang stay possible.
    let word = '';
    let score = priorWeight * (unknownZipf - 9) * Math.LN10 - unknownPerLetter * m;
    for (let i = 0; i < m; i++) {
      const l = this.taps[start + i]!.letters;
      let best = 0;
      for (let c = 1; c < 26; c++) if (l[c]! > l[best]!) best = c;
      word += LETTERS[best];
      score += l[best]!;
    }
    const lex = this.byLength.get(m);
    if (lex) {
      const rows = Array.from({ length: m }, (_, i) => this.taps[start + i]!.letters);
      for (let w = 0; w < lex.words.length; w++) {
        let s = priorWeight * lex.logp[w]!;
        const base = w * m;
        for (let i = 0; i < m && s > score; i++) s += rows[i]![lex.codes[base + i]!]!;
        if (s > score) {
          score = s;
          word = lex.words[w]!;
        }
      }
    }
    return { word, score };
  }

  /** The best reading of all taps so far. A trailing space shows once the last word is closed. */
  text(): string {
    const n = this.taps.length;
    if (!n) return '';
    // best[i]: score of the best reading of the first i taps that ends just after a space
    // (or at the start). A word is followed by a space tap, except the last word of the line.
    const best = new Float64Array(n + 2).fill(-Infinity);
    const from = new Int32Array(n + 2).fill(-1);
    const how = new Array<string>(n + 2).fill('');
    best[0] = 0;
    const END = n + 1; // the line ends in an unfinished word
    for (let i = 0; i <= n; i++) {
      if (best[i] === -Infinity) continue;
      // a space tap right here (two spaces in a row, or a leading space)
      const stray = i < n ? best[i]! + this.taps[i]!.space + this.options.emptyWord : -Infinity;
      if (stray > best[i + 1]!) {
        best[i + 1] = stray;
        from[i + 1] = i;
        how[i + 1] = ' ';
      }
      for (let m = 1; m <= MAX_WORD && i + m <= n; m++) {
        const seg = this.segments[i + m - 1]![m - 1]!;
        const end = i + m;
        if (end === n) {
          if (best[i]! + seg.score > best[END]!) {
            best[END] = best[i]! + seg.score;
            from[END] = i;
            how[END] = seg.word;
          }
        } else {
          const total = best[i]! + seg.score + this.taps[end]!.space;
          if (total > best[end + 1]!) {
            best[end + 1] = total;
            from[end + 1] = i;
            how[end + 1] = seg.word + ' ';
          }
        }
      }
    }
    let at = best[END]! >= best[n]! ? END : n;
    const parts: string[] = [];
    while (at > 0 && from[at]! >= 0) {
      parts.push(how[at]!);
      at = from[at]!;
    }
    return parts.reverse().join('');
  }
}
