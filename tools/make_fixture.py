"""Writes src/fixtures/parity.json: made-up hand pictures and taps, the inputs features.py derives
from them, and a tiny random model with its outputs. A test runs the app's code on the same data."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import features as F
import train

rng = np.random.default_rng(7)
base = {s: rng.normal(0, 0.03, (21, 3)) + [0.72 if s == 'L' else 0.28, 0.7, 0] for s in 'LR'}
frames, t = [], 1000.0
for i in range(900):  # 30 s at about 30 pictures a second
    t += 33 + rng.normal(0, 1.5)
    hands = []
    for s in 'LR':
        if rng.random() < 0.06:
            continue  # the tracker sometimes loses a hand
        lm = base[s] + rng.normal(0, 0.004, (21, 3)) + [0.01 * np.sin(i / 40), 0.008 * np.cos(i / 55), 0]
        hands.append({'lm': [round(float(v), 4) for v in lm.ravel()]})
    if rng.random() < 0.03:
        hands.append({'lm': [round(float(v), 4) for v in (base['L'] * [1, 1, 1] + rng.normal(0, 0.002, (21, 3)) - [0.0, 0.05, 0]).ravel()]})
    frames.append({'t': round(t, 1), 'hands': hands})
T = np.array([f['t'] for f in frames])
taps = [round(float(x), 1) for x in np.sort(rng.uniform(T[0] + 50, T[-1] - 150, 40))]
X = F.features(frames, T, taps)

n = X.shape[1]
classes = list('abc ')
med = np.nanmedian(X, axis=0); med[~np.isfinite(med)] = 0
class Net:  # just enough of a fitted net for train.export
    def __init__(self):
        self.coefs_ = [rng.normal(0, 0.05, (n, 12)), rng.normal(0, 0.4, (12, len(classes)))]
        self.intercepts_ = [rng.normal(0, 0.1, 12), rng.normal(0, 0.1, len(classes))]
model = train.export(dict(median=med, mean=rng.normal(0, 0.1, n), scale=rng.uniform(0.5, 1.5, n), nets=[Net(), Net()], classes=classes), {})
P = train.predict(model, X)
json.dump({'frames': frames, 'taps': taps, 'features': [[None if not np.isfinite(v) else round(float(v), 9) for v in row] for row in X],
           'model': model, 'probabilities': [[round(float(v), 9) for v in row] for row in P]},
          open(__file__.rsplit('/', 2)[0] + '/src/fixtures/parity.json', 'w'))
print('fixture:', len(frames), 'pictures,', len(taps), 'taps,', n, 'inputs; NaN share', round(float(np.mean(~np.isfinite(X))), 3))
