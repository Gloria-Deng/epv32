"""整理时序 KWS 重训结果并写回 results/bench/kws。"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.stats import binomtest

repo = Path(sys.argv[1])
job = sys.argv[2]
root = Path(__file__).resolve().parent.parent / f'wuzhen_{job}_temporal'
target = repo / '03_实验与结果/results/bench/kws'
variants = []

for n in (1, 2):
    source = root / f'pool{n}'
    out = target / f'wuzhen_{job}_pool{n}'
    out.mkdir(parents=True, exist_ok=True)
    for name in ('model.pt', 'quant.json', 'quantized.npz', 'validation.json', 'eval.json'):
        shutil.copy2(source / name, out / name)
    train = json.loads((source / 'train.json').read_text(encoding='utf-8'))
    for key in ('state_path', 'state_sha256'):
        train.pop(key, None)
    train['checkpoint'] = 'model.pt'
    (out / 'train.json').write_text(json.dumps(train, indent=2) + '\n', encoding='utf-8')
    validation = json.loads((out / 'validation.json').read_text(encoding='utf-8'))
    test = json.loads((out / 'eval.json').read_text(encoding='utf-8'))
    variants.append((n, validation, test))

selected, _, chosen = max(variants, key=lambda result: result[1]['selected']['macro_recall'])
reference = json.loads((target / 'wuzhen_50486542_calibrated/eval.json').read_text(encoding='utf-8'))
labels = np.asarray(chosen['labels'])
assert all(comp[2]['labels'] == chosen['labels'] for comp in variants) and reference['labels'] == chosen['labels']
old = np.asarray(reference['int8']['predictions']) == labels
new = np.asarray(chosen['int8']['predictions']) == labels
recovered = int((~old & new).sum())
lost = int((old & ~new).sum())
comparison = {'job': job, 'selection': 'highest macro recall on balanced held-out validation clips',
              'selected_pool_bins': selected, 'variants': [
                  {'pool_bins': num, 'int8_weight_bytes': 1568 + 192*(num-1),
                   'validation_macro_recall': v['selected']['macro_recall'],
                   'validation_samples': v['validation_samples'],
                   'test_float_top1': t['top1'], 'test_int8_top1': t['top1_int8'],
                   'test_macro_recall': t['int8']['macro_recall'],
                   'test_int8_hits': t['int8']['top1_hits'], 'samples': t['samples']}
                  for num, v, t in variants],
              'selected_vs_previous': {'newly_correct': recovered, 'newly_incorrect': lost,
                                       'mcnemar_exact_p': binomtest(min(recovered,lost), recovered+lost).pvalue
                                       if recovered+lost else 1.0}}
dest = target / f'wuzhen_{job}_temporal_comparison.json'
dest.write_text(json.dumps(comparison, indent=2) + '\n', encoding='utf-8')
print(json.dumps(comparison))
