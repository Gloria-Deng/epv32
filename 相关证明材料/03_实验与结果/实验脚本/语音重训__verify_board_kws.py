"""用 PYNQ-Z2 实板复核 KWS 推理结果与软件参考一致。"""
import argparse
import json
from pathlib import Path
import re
import sys
from statistics import median

import numpy as np

sys.path.insert(0, str(Path.cwd() / 'tools'))
from kws_data import CLASSES, collect_split, features_from_wav, utc_now
from kws_model import forward_int8
from train_kws import load_quant_bundle

ap = argparse.ArgumentParser()
ap.add_argument('bundle', type=Path)
ap.add_argument('capture', type=Path)
ap.add_argument('test_root', type=Path)
ap.add_argument('out', type=Path)
args = ap.parse_args()
capture = args.capture.read_text(encoding='utf-8-sig')
evaluation = json.loads((args.bundle / 'eval.json').read_text(encoding='utf-8'))
rows = collect_split(args.test_root, 'test', args.test_root)
labels = [label for _, label in rows]
if labels != evaluation['labels']:
    raise ValueError('Board replay and offline evaluation used different sample order')
scores = np.asarray([[int(v) for v in line.split()] for line in re.findall(r'^KWS_LOGITS=([\d -]+)$', capture, re.M)])
cycles, predictions = map(list, zip(*[(int(c), int(p)) for c, p in re.findall(r'^MODE EPV cycles=(\d+) top1=(\d+)$', capture, re.M)]))
diffs = [int(d) for d in re.findall(r'^KWS_DIFF=(\d+)$', capture, re.M)]
if ('EPV32_PYNQ_OK' not in capture or len(diffs) != len(rows) or len(cycles) != len(rows)
        or scores.shape != (len(rows), len(CLASSES)) or any(diffs)):
    raise ValueError('Incomplete board run or scalar output mismatch')
if predictions != evaluation['int8']['predictions']:
    raise ValueError('Board predictions differ from the offline evaluation')
q, _, _ = load_quant_bundle(args.bundle)
for start in range(0, len(rows), 128):
    features = np.stack([features_from_wav(wav) for wav, _ in rows[start:start + 128]])
    expected, _ = forward_int8(features, q)
    if not np.array_equal(expected, scores[start:start + len(expected)]):
        raise ValueError(f'Python score mismatch in samples {start} to {start + len(expected) - 1}')
clock = float(re.search(r'^EPV32 FCLK0=([0-9.]+) MHz$', capture, re.M)[1])
hits = sum(a == b for a, b in zip(labels, predictions))
result = dict(tested_utc=utc_now(), samples=len(rows), top1_hits=hits, top1=hits/len(rows),
              clock_mhz=clock, median_cycles=median(cycles), median_ms=median(cycles)/(clock*1000),
              scalar_layer_mismatches=sum(diffs), python_scores_compared=scores.size,
              offline_pred_mismatches=0, classes=CLASSES)
args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result))
