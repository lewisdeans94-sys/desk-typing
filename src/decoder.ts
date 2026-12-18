// Word-level autocorrect. Each tap is not one certain key but a spread of likely keys; when a
// word ends, pick the dictionary word that best explains all its taps together, weighted by how
// common the word is. A tap that slipped a row is cheap to forgive when only one real word fits.

/** How likely each letter is for one tap (letter → probability). */
export type KeyProbs = Record<string, number>;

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

export interface DecodeOptions {
  /** Weight of word frequency against the taps (1 = plain probability). */
  priorWeight: number;
  /** Zipf frequency granted to the literal letters when they are not a known word. */
  unknownZipf: number;
}

export const DECODE_DEFAULTS: DecodeOptions = { priorWeight: 1, unknownZipf: 1 };

const FLOOR = 1e-7;

export interface Decoded {
  word: string;
  /** The most likely letter of each tap taken alone. */
  literal: string;
}

/** The best reading of one word's taps. Falls back to the literal letters when nothing fits better. */
export function decodeWord(taps: readonly KeyProbs[], lexicon: Lexicon, options: DecodeOptions = DECODE_DEFAULTS): Decoded {
  let literal = '';
  let literalFit = 0;
  for (const tap of taps) {
    let best = '';
    let bestP = 0;
    for (const letter in tap) {
      if (tap[letter]! > bestP) {
        bestP = tap[letter]!;
        best = letter;
      }
    }
    literal += best;
    literalFit += Math.log(Math.max(bestP, FLOOR));
  }
  if (!taps.length) return { word: '', literal: '' };

  // Unknown words (names, slang) stay possible: the literal letters compete as a very rare word.
  let word = literal;
  let bestScore = literalFit + options.priorWeight * (options.unknownZipf - 9) * Math.LN10;
  for (const entry of lexicon.byLength.get(taps.length) ?? []) {
    let score = options.priorWeight * entry.logp;
    for (let i = 0; i < taps.length && score > bestScore; i++) {
      score += Math.log(Math.max(taps[i]![entry.word[i]!] ?? 0, FLOOR));
    }
    if (score > bestScore) {
      bestScore = score;
      word = entry.word;
    }
  }
  return { word, literal };
}
