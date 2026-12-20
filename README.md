# Desk Typing

Type on a bare desk. A phone's camera watches your hands, its microphone hears each tap, a model
trained on your own typing guesses the key, and a predictive decoder rereads the whole line after
every tap, so individual taps do not have to be exact. Everything runs on the phone in the browser;
nothing is uploaded.

This is a prototype. The bundled model was trained on four sessions with the phone standing in
front of the typist; on sessions it had not seen it gets about 60% of keys right and, after
decoding, about 60% of words. It only suits that camera position.

## Using it

1. Open the page on the phone in Safari (it must be served over https) and press **Start**. Allow
   the camera and microphone.
2. Put the phone where the camera sees both whole hands, in bright light.
3. Rest your fingers on an imaginary home row and type. The faint last word is still a guess, and
   earlier words can change as later taps make the meaning clearer.
4. **Undo** removes the last tap, **Enter** starts a new line, **Copy** copies the text.

Settings has the camera choice, tap sensitivity (with a live meter) and the two recorders below.
Add `?cpu` to the address if hand tracking misbehaves on a device.

## Teaching it your typing

Settings → **Start a training session** shows eight sentences and labels every tap with the letter
it stood for (about three minutes; four sets of sentences). It saves a data file with hand
landmarks, sound levels and labels, with no video or sound. Train a model from those files:

```bash
pip install numpy scikit-learn
python3 tools/train.py --view front --out public/model.json session1.json session2.json ...
```

Keep the camera position the same for training and use. `tools/make_fixture.py` regenerates the
made-up fixture that a test uses to keep the app's feature and model code identical to the Python.

## How it works

| File | Role |
| --- | --- |
| `src/triggers.ts` | Hearing taps: an onset detector for soft 40–400 Hz thuds, tuned on a real recording. |
| `public/tap-worklet.js` | Listens on the audio thread so no tap is missed while the page is busy. |
| `src/features.ts` | Model inputs: both hands in the pictures around a tap, each fingertip measured from its own resting spot. Mirrors `tools/features.py`. |
| `src/model.ts` | Runs the trained model (a small ensemble of neural nets with 8-bit weights). |
| `src/sentence.ts` | The predictive decoder: best split of a line's taps into dictionary words and spaces. |
| `src/training.ts` | Sentences for training sessions and their tap-by-tap labelling. |
| `src/sample.ts` | Recorders: training logs, and short video samples for diagnosis. |
| `src/main.ts` | Camera, MediaPipe hand tracking, sound, drawing, settings. |
| `tools/` | Python: `features.py`, `train.py` (writes `public/model.json`), `make_fixture.py`. |

## Commands

```bash
npm install
npm run dev       # dev server on the LAN (camera needs https or localhost)
npm test
npm run build     # typecheck + production build into dist/
```

`npm run assets` (run automatically) copies the hand-tracking runtime into `public/wasm` and downloads
the hand model into `public/models`, so the app serves them itself.

## Word list

`public/words-en.txt` (word and Zipf frequency per line) was generated with the
[wordfreq](https://github.com/rspeer/wordfreq) library by Robyn Speer. Its data is licensed
CC BY-SA 4.0 and draws on the sources listed in that project's README.
