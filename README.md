# Desk Typing

Type on a bare desk. A propped-up phone watches your hands with its camera, hears each tap with its
microphone (and feels it through the desk with its motion sensor), and works out which key you hit.
Everything runs on the phone in the browser; nothing is uploaded.

This is a prototype to find out how accurate the idea can be.

## Using it

1. Open the page on the phone in Safari (it must be served over https) and press **Start**. Allow the
   camera, microphone and motion sensor.
2. Prop the phone in landscape, raised 20–30 cm and tilted so the front camera looks down at the desk.
3. Print the keyboard sheet (Settings → Printable keyboard sheet) at 100% scale and lay it on the desk,
   or just use the keyboard drawn on screen.
4. Press **Place keyboard** and drag markers 1–4 onto the sheet's corners. Redo this if the phone moves.
5. Tap keys. A green ring is a key press, a red ring is a tap that missed the keyboard.

Settings has sliders for tap sensitivity, how far a finger must move to count, and camera delay.
Add `?cpu` to the address if hand tracking misbehaves on a device.

## How it works

| File | Role |
| --- | --- |
| `src/geometry.ts` | Homography between the camera image and the keyboard plane. |
| `src/layout.ts` | The keyboard in key units, point → key lookup, text editing. |
| `src/triggers.ts` | Spike detection for "a tap happened now" (microphone, motion sensor). |
| `src/fingers.ts` | Hand tracking across frames; picks the finger that moved around a tap. |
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
