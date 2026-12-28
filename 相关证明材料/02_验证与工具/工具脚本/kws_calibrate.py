"""Select EPV32 activation ranges on validation audio, then evaluate once on the public test set."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '02_验证与工具/流程脚本'))
from atomic_json import write_json_atomic
from kws_data import (CLASSES, collect_split, features_from_pcm, features_from_wav, load_samples,
                      read_wav_pcm16, round_half_away, utc_now)
from kws_model import (BIAS_NAMES, MULT_NAMES, WEIGHT_NAMES, _depthwise_acc, _jsonable_quant,
                       _quant_weight, _standard_acc, forward_int8, load_float_model,
                       pick_multiplier, pool_int8, requant_int8, state_from_torch)
from train_kws import DEFAULT_SAMPLES, MODEL_INPUT_DIVISOR, load_quant_bundle

LAYERS = ('conv1', 'dw1', 'pw1', 'dw2', 'pw2')


def load_row(row):
    source, label = row
    if isinstance(source, tuple):
        path, start = source
        feat = features_from_pcm(read_wav_pcm16(path)[start:start + 16000])
    else:
        feat = features_from_wav(source)
    return feat, label


def read_features(pool, rows):
    features, labels = zip(*pool.imap(load_row, rows, chunksize=32))
    return np.stack(features), np.asarray(labels)


def relu_references(model, features):
    x = torch.from_numpy(features.transpose(0, 2, 1)).float() / MODEL_INPUT_DIVISOR
    result = {}
    layers = (model.conv1, model.block1.dw, model.block1.pw, model.block2.dw, model.block2.pw)
    with torch.inference_mode():
        for name, layer in zip(LAYERS, layers):
            x = torch.relu(layer(x))
            result[name] = x.transpose(1, 2).numpy()
        result['fc'] = model.fc(model.pool_features(x)).numpy()
    return result


def equalize_channels(state, ref, strength):
    adjusted = {k: a.copy() for k, a in state.items()}
    factors = {}
    for name, nxt in zip(LAYERS, (*LAYERS[1:], 'fc')):
        rms = np.sqrt(np.mean(ref[name] ** 2, axis=(0, 1)))
        center = np.median(rms[rms > 0])
        ratio = (center / np.maximum(rms, center / 8)).clip(0.125, 8) ** strength
        factors[name] = ratio
        w, successor = adjusted[name + '_w'], adjusted[nxt + '_w']
        w *= ratio.reshape((-1,) + (1,) * (w.ndim - 1))
        adjusted[name + '_b'] *= ratio
        if nxt.startswith('dw'):
            successor /= ratio[:, None]
        elif nxt == 'fc':
            successor /= np.tile(ratio, successor.shape[1] // ratio.size)[None, :]
        else:
            successor /= ratio[None, :]
    return adjusted, factors


def calibrate(state, features, ref, percentile, strength, bias):
    state, factors = equalize_channels(state, ref, strength)
    x = features
    si = 1.0 / MODEL_INPUT_DIVISOR
    q = {'input_scale': si, 'calibration_samples': len(features), 'classes': CLASSES,
         'target_class': CLASSES.index('yes'), 'settings': {'activation_percentile': percentile,
         'channel_equalization_strength': strength, 'bias_compensation': bias}}
    for name in (*LAYERS, 'fc'):
        w, sw = _quant_weight(state[name + '_w'])
        last = name == 'fc'
        if last:
            x = pool_int8(x, w.shape[1])
            acc = x.astype(np.int64) @ w.astype(np.int64).T
        elif name.startswith('dw'):
            w = w.T
            acc = _depthwise_acc(x, w)
        else:
            tensor = w if name == 'conv1' else w[:, None, :]
            acc = _standard_acc(x, tensor, tensor.shape[1])
        sb = si * sw
        b = round_half_away(state[name + '_b'] / sb).astype(np.int32)
        acc += b
        real = acc.astype(np.float64) * sb
        desired = ref[name] if last else ref[name] * factors[name]
        visible = np.abs(real) if last else np.maximum(real, 0)
        so = max(float(np.percentile(visible, percentile)) / 127, 1e-12)
        shift, mult = pick_multiplier(sb / so)
        if bias:
            axes = tuple(range(desired.ndim - 1))

            current = requant_int8(acc, mult, shift, relu=not last).astype(np.float64) * so
            delta = round_half_away(np.mean(desired - current, axis=axes) / sb).astype(np.int32)
            b += delta
            acc += delta
        x = requant_int8(acc, mult, shift, relu=not last)
        q.update({name + '_w': w, name + '_b': b, name + '_shift': shift,
                  name + '_m': mult.astype(np.int32), name + '_multiplier': mult.astype(np.int32),
                  name + '_scale': so, name + '_weight_scale': sw})
        si = so
    return q


def metrics(y, pred):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    recalls = np.diag(confusion) / confusion.sum(axis=1)
    target = CLASSES.index('yes')
    return dict(top1=float((y == pred).mean()), top1_hits=int((y == pred).sum()),
                macro_recall=float(recalls.mean()), min_recall=float(recalls.min()),
                recall={key: float(v) for key, v in zip(CLASSES, recalls)},
                target_misses=int(sum(y == target) - confusion[target, target]),
                false_triggers=int(sum(pred == target) - confusion[target, target]),
                confusion=confusion.tolist())


def predict(q, x):
    scores = np.concatenate([forward_int8(x[i:i+256], q)[0] for i in range(0, len(x), 256)])
    return scores.argmax(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_float_model(args.checkpoint)
    state = state_from_torch(model)
    old, _, _ = load_quant_bundle(args.original)
    with Pool(args.workers) as pool:
        train = collect_split(args.train, 'train')
        idx = np.linspace(0, len(train) - 1, 2048, dtype=int)
        cal, _ = read_features(pool, [train[i] for i in idx])
        valid_rows = collect_split(args.train, 'valid')
        sample = np.random.default_rng(20261202)
        by_class = [[r for r in valid_rows if r[1] == i] for i in range(len(CLASSES))]
        valid, yv = read_features(pool, [rows[i] for rows in by_class for i in sample.choice(len(rows), min(160, len(rows)), replace=False)])
        ref = relu_references(model, cal)
        best = old
        initial = metrics(yv, predict(old, valid))
        best_score = initial['macro_recall']
        records = [{'method': 'absolute_max', **initial}]
        print('CAL_INPUT', len(cal), len(valid), 'ORIGINAL', initial['top1'], initial['macro_recall'], flush=True)
        for strength in (0.0, 0.5, 1.0):
            for percentile in (99.0, 99.5, 99.9, 99.99, 100.0):
                for bias in (False, True):
                    q = calibrate(state, cal, ref, percentile, strength, bias)
                    m = metrics(yv, predict(q, valid))
                    records.append({**q['settings'], **m})
                    print('CAL_OPTION', percentile, strength, bias, m['top1'], m['macro_recall'], flush=True)
                    if m['macro_recall'] > best_score:
                        best, best_score = q, m['macro_recall']
        chosen = max(records, key=lambda a: a['macro_recall'])
        write_json_atomic(str(args.out / 'validation.json'), {'calibration_samples': len(cal), 'validation_samples': len(valid), 'selected': chosen, 'candidates': records})
        print('CAL_SELECTED', {k: v for k, v in chosen.items() if k not in ('recall', 'confusion')}, flush=True)
        t, yt = read_features(pool, collect_split(args.train, 'test', args.test))
    pred = predict(best, t)
    fp = relu_references(model, t)['fc'].argmax(axis=1)
    before = predict(old, t)
    evidence = {'created_utc': utc_now(), 'samples': len(t), 'classes': CLASSES, 'labels': yt.tolist(),
                'predictions': fp.tolist(), 'top1': float((fp == yt).mean()), 'top1_int8': float((pred == yt).mean()),
                'float': metrics(yt, fp), 'original_int8': metrics(yt, before), 'int8': {**metrics(yt, pred), 'predictions': pred.tolist()},
                'selected_on_validation': chosen}
    write_json_atomic(str(args.out / 'eval.json'), evidence)
    if best is not old:
        x, labels, _, _ = load_samples(DEFAULT_SAMPLES)
        output = _jsonable_quant(best)
        output.update(weights='remote-hpc-trained', created_utc=utc_now(), calibration=best['settings'])
        write_json_atomic(str(args.out / 'quant.json'), output)
        np.savez_compressed(args.out / 'quantized.npz', features=x, labels=labels,
                            **{name: best[name] for name in WEIGHT_NAMES + BIAS_NAMES + MULT_NAMES})
    print('CAL_RESULT', len(t), evidence['top1'], evidence['top1_int8'], flush=True)


if __name__ == '__main__':
    main()
