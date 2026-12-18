// Sentences for training sessions: lower-case letters and spaces only, covering every letter in
// many different neighbours. One session types one set (about three minutes).

export const TRAINING_SETS: readonly (readonly string[])[] = [
  [
    'the quick brown fox jumps over the lazy dog',
    'pack my box with five dozen liquor jugs',
    'how vexingly quick daft zebras jump',
    'she sells sea shells by the sea shore',
    'a journey of a thousand miles begins with a single step',
    'my favourite pizza has extra cheese and jalapeno',
    'we quickly fixed the broken zipper on his jacket',
    'bright vixens jump while dozy fowl quack',
  ],
  [
    'sphinx of black quartz judge my vow',
    'the five boxing wizards jump quickly',
    'it was the best of times it was the worst of times',
    'please bring me a glass of water and a slice of lemon',
    'every good boy deserves fudge and a quiet evening',
    'jack amazed a few girls by dropping the antique onyx vase',
    'there is no place like home for the holidays',
    'can you explain why the sky looks blue at noon',
  ],
  [
    'waltz bad nymph for quick jigs vex',
    'quick zephyrs blow vexing daft jim',
    'all that glitters is not gold but it is still shiny',
    'the weather in july was hot hazy and humid',
    'i think we should book a table for six people',
    'two driven jocks help fax my big quiz',
    'keep your eyes on the road and your hands on the wheel',
    'what time does the next train leave for zurich',
  ],
  [
    'glib jocks quiz nymph to vex dwarf',
    'the job requires extra pluck and zeal from every young wage earner',
    'just keep examining every low bid quoted for zinc etchings',
    'a wizard quickly jinxed the gnomes before they vaporized',
    'could you pass me the salt and pepper please',
    'my brother plays the guitar in a jazz quartet',
    'we need exactly a dozen fresh eggs from the market',
    'thank you very much for your help with the project',
  ],
];

export interface TrainingState {
  set: number;
  sentence: number;
  /** Characters of the current sentence already tapped. */
  position: number;
}

export interface TrainingStep {
  state: TrainingState;
  /** The character this tap stood for. */
  label: string;
  /** True when that tap completed the last sentence of the set. */
  finished: boolean;
}

/** Count one tap: it stands for the next character, and the session moves on. */
export function trainingTap(state: TrainingState): TrainingStep {
  const sentences = TRAINING_SETS[state.set % TRAINING_SETS.length]!;
  const text = sentences[state.sentence]!;
  const label = text[state.position]!;
  let { sentence, position } = state;
  position++;
  let finished = false;
  if (position >= text.length) {
    if (sentence + 1 >= sentences.length) finished = true;
    else {
      sentence++;
      position = 0;
    }
  }
  return { state: { set: state.set, sentence, position }, label, finished };
}
