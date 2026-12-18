# Desk Typing

Type on a bare desk. A propped-up phone watches your hands with its camera, hears each tap with its
microphone (and feels it through the desk with its motion sensor), and works out which key you hit.
Everything runs on the phone in the browser; nothing is uploaded.

This is a prototype to find out how accurate the idea can be.

## Using it

1. Open the page on the phone in Safari (it must be served over https) and press **Start**. Allow the
   camera, microphone and motion sensor.
2. Stand the phone upright at the back of the desk, screen facing you. Portrait is best: the camera
   sits higher, so it sees the keys from a steeper angle. Keep it as close to vertical as it will stand.
3. Print the keyboard sheet (Settings → Printable keyboard sheet) at 100% scale and lay it 20–30 cm in
   front of the phone, or just use the keyboard drawn on screen.
4. Press **Place keyboard** and drag markers 1–4 onto the sheet's corners, then **Done placing**. The view
   then shows only the keyboard strip and the typed text gets the rest of the screen. Redo this if the
   phone moves.
5. Settings → **Tune aim**, then tap J five times. This measures how far above the desk your fingertip
   is tracked, which matters a lot from a low camera.
6. Tap keys. A green ring is a key press, a red ring is a tap that missed the keyboard.

The small grey line under the status shows hands seen, pictures per second and the camera angle. Below
about 20° the key rows are too squashed to tell apart reliably.

Settings has sliders for tap sensitivity, how far a finger must move to count, and camera delay.
Add `?cpu` to the address if hand tracking misbehaves on a device.

## How it works

| File | Role |
| --- | --- |
| `src/geometry.ts` | Homography between the camera image and the keyboard plane; camera pose from the keyboard outline, so a fingertip a few mm above the desk maps to the key under it. |
| `src/layout.ts` | The keyboard in key units, point → key lookup, text editing. |
| `src/decoder.ts` | Word-level autocorrect: picks the dictionary word that best explains a word's taps. |
| `src/triggers.ts` | Hearing taps: an onset detector for the microphone (soft 40–400 Hz thuds, tuned on a real recording) and spike detection for the motion sensor. |
| `src/fingers.ts` | Hand tracking across frames; picks the finger that moved around a tap. |
| `src/training.ts` | Sentences for training sessions and the tap-by-tap labelling of them. |
| `src/sample.ts` | Records a sample for tuning: camera video with sound plus a log of landmarks, sound and motion levels, heard taps and chosen keys. |
| `public/tap-worklet.js` | Listens to the microphone on the audio thread so no tap is missed while the page is busy. |
| `src/main.ts` | Camera, MediaPipe hand tracking, sensors, drawing, settings. |
| `src/print.ts`, `print.html` | The printable keyboard sheet (19 mm keys). |

## Commands

```bash
npm install
npm run dev       # dev server on the LAN (camera needs https or localhost)
npm test
npm run build     # typecheck + production build into dist/
```

`npm run assets` (run automatically) copies the hand-tracking runtime into `public/wasm` and downloads
the model into `public/models`, so the app serves them itself.

## Word list

`public/words-en.txt` (word and Zipf frequency per line) was generated with the
[wordfreq](https://github.com/rspeer/wordfreq) library by Robyn Speer. Its data is licensed
CC BY-SA 4.0 and draws on the sources listed in that project's README.
