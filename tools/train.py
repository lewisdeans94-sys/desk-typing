"""Trains the key model from training-session logs and writes it for the app.

    python3 tools/train.py --out public/model.json session1.json session2.json ...

The model is a small ensemble of neural nets over the features in features.py. Weights are stored
as 8-bit integers with one scale per layer, which keeps the file near 1 MB."""
import argparse, base64, json, sys, warnings
import numpy as np
from sklearn.neural_network import MLPClassifier
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import features as F

warnings.filterwarnings('ignore')
HIDDEN = (256, 64)
ALPHA = 3.0
NETS = 3


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def quantise(w):
    scale = float(np.abs(w).max()) / 127 or 1.0
    return np.clip(np.round(w / scale), -127, 127).astype(np.int8), scale


def fit(X, y, seeds=range(NETS)):
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0
    Xi = np.where(np.isfinite(X), X, med)
    mean = Xi.mean(0)
    std = Xi.std(0)
    std[std == 0] = 1
    Xs = (Xi - mean) / std
    nets = [MLPClassifier(HIDDEN, alpha=ALPHA, max_iter=600, random_state=s).fit(Xs, y) for s in seeds]
    return dict(median=med, mean=mean, scale=std, nets=nets, classes=list(nets[0].classes_))


def export(model, decoder):
    nets = []
    for net in model['nets']:
        layers = []
        for w, b in zip(net.coefs_, net.intercepts_):
            q, scale = quantise(w.T)  # stored one row per output unit
            layers.append(dict(rows=int(w.shape[1]), cols=int(w.shape[0]), scale=scale, w=b64(q), b=b64(b.astype(np.float32))))
        nets.append(dict(layers=layers))
    return dict(version=1, classes=model['classes'], offsets=list(F.OFFSETS), inputs=int(len(model['median'])),
                median=b64(model['median'].astype(np.float32)), mean=b64(model['mean'].astype(np.float32)),
                scale=b64(model['scale'].astype(np.float32)), nets=nets, decoder=decoder)


def predict(exported, X):
    """Runs the exported (quantised) model exactly as the app does."""
    f32 = lambda s: np.frombuffer(base64.b64decode(s), dtype=np.float32).astype(np.float64)
    med, mean, scale = f32(exported['median']), f32(exported['mean']), f32(exported['scale'])
    Xs = (np.where(np.isfinite(X), X, med) - mean) / scale
    total = 0
    for net in exported['nets']:
        a = Xs
        for k, layer in enumerate(net['layers']):
            w = np.frombuffer(base64.b64decode(layer['w']), dtype=np.int8).reshape(layer['rows'], layer['cols']).astype(np.float64) * layer['scale']
            a = a @ w.T + f32(layer['b'])
            if k < len(net['layers']) - 1:
                a = np.maximum(a, 0)
        a = a - a.max(1, keepdims=True)
        p = np.exp(a)
        total = total + p / p.sum(1, keepdims=True)
    return total / len(exported['nets'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--view', default='', help='a note saved in the file, e.g. "front" or "overhead"')
    ap.add_argument('sessions', nargs='+')
    args = ap.parse_args()
    Xs, ys = [], []
    for path in args.sessions:
        _, frames, T, taps = F.load(path)
        Xs.append(F.features(frames, T, [t['t'] for t in taps]))
        ys.append(np.array([t['ch'] for t in taps]))
        print(f'{path}: {len(taps)} taps')
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = fit(X, y)
    out = export(model, dict(priorWeight=1.0, unknownZipf=0.5, unknownPerLetter=1.5, emptyWord=float(np.log(1e-3))))
    out['view'] = args.view
    out['taps'] = int(len(y))
    P = predict(out, X)
    print(f'trained on {len(y)} taps; fit on its own training data {np.mean(np.array(out["classes"])[P.argmax(1)] == y):.0%} (not a measure of accuracy)')
    json.dump(out, open(args.out, 'w'))
    print('wrote', args.out)
