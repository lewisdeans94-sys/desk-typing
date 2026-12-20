"""Turns a recorded session into model inputs. src/features.ts computes the same numbers in the
app; tools/make_fixture.py writes a fixture that a test uses to keep the two in step."""
import json
import numpy as np

TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
OFFSETS = (-66, -33, 0, 33, 66, 100)  # pictures sampled around each tap (ms)
LOOKBACK = 3                           # pictures back, for fingertip velocity
HOME_WINDOW_MS = 20000                 # a hand's resting place = its median over this long
HOME_MIN = 15
PER_HAND = 88


def load(path):
    """Session log -> (meta, frames, frame times, labelled taps). Redone sentences are dropped."""
    j = json.load(open(path))
    frames = j['frames']
    times = np.array([f['t'] for f in frames], dtype=float)
    taps = []
    for entry in j['labels']:
        if 'redo' in entry:
            taps = [t for t in taps if t['s'] != entry['redo']]
        else:
            taps.append(entry)
    return j, frames, times, taps


def hands_by_side(frame):
    """{'L': 21x3, 'R': 21x3}: 'L' is the hand on the picture's right half (the typist's left when
    the camera faces them). Two hands on one side: keep the larger, the other is usually a ghost."""
    out = {}
    for h in frame['hands']:
        lm = np.array(h['lm'], dtype=float).reshape(21, 3)
        side = 'L' if lm[PALM, 0].mean() > 0.5 else 'R'
        if side in out and np.linalg.norm(lm[0, :2] - lm[9, :2]) < np.linalg.norm(out[side][0, :2] - out[side][9, :2]):
            continue
        out[side] = lm
    return out


def homes(H, T):
    """For each picture and side: median palm centre, hand size and five fingertips over the last
    HOME_WINDOW_MS (NaN until HOME_MIN pictures of that hand have been seen)."""
    out = {}
    for s in 'LR':
        rows = np.full((len(H), 13), np.nan)
        for i, h in enumerate(H):
            lm = h.get(s)
            if lm is not None:
                rows[i] = [*lm[PALM, :2].mean(0), np.linalg.norm(lm[0, :2] - lm[9, :2]), *lm[TIPS, :2].ravel()]
        res = np.full_like(rows, np.nan)
        j0 = 0
        for i in range(len(H)):
            while T[i] - T[j0] > HOME_WINDOW_MS:
                j0 += 1
            seg = rows[j0:i + 1]
            seg = seg[np.isfinite(seg[:, 0])]
            if len(seg) >= HOME_MIN:
                res[i] = np.median(seg, axis=0)
        out[s] = res
    return out


def hand_feats(lm, prev, hm):
    if lm is None or not np.isfinite(hm[0]):
        return [np.nan] * PER_HAND
    S = hm[2]
    palm = lm[PALM, :2].mean(0)
    size = np.linalg.norm(lm[0, :2] - lm[9, :2]) + 1e-6
    rel = ((lm[1:, :2] - palm) / size).ravel()
    z = lm[1:, 2] / size
    tips = ((lm[TIPS, :2] - hm[3:].reshape(5, 2)) / S).ravel()  # each fingertip from its own resting spot
    vel = [np.nan] * 10 if prev is None else ((lm[TIPS, :2] - prev[TIPS, :2]) / S).ravel()
    ext = [(lm[t, 1] - lm[t - 3, 1]) / size for t in TIPS]
    return [*((palm - hm[:2]) / S), size / S, *rel, *z, *tips, *vel, *ext]


def features(frames, T, tap_times):
    H = [hands_by_side(f) for f in frames]
    hm = homes(H, T)
    X = []
    for t in tap_times:
        row = []
        for d in OFFSETS:
            i = int(np.argmin(np.abs(T - (t + d))))
            p = max(0, i - LOOKBACK)
            for s in 'LR':
                row += hand_feats(H[i].get(s), H[p].get(s), hm[s][i])
        X.append(row)
    return np.array(X, dtype=float)
