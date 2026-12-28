"""从头训练 CIFAR-10 小卷积网络并导出 INT8 权重。"""
from io import BytesIO
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.nn import functional as F

workspace = Path(__file__).resolve().parents[2]
root = workspace
local_data = workspace / 'data' / '完整数据'
default_data = local_data if (local_data / 'CIFAR-10' / 'cifar10-train.parquet').exists() else Path('G:/我的云端硬盘/CIE高校/01_复现数据')
data_root = Path(os.environ.get('EPV32_DATA_ROOT') or default_data) / 'CIFAR-10'
output_dir = workspace / 'experiments' / '图像重训输出'
output_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'tools'))
import train_cifar_int8 as trainer
from train_cifar_int8 import build_model, downsample, forward_int8, make_int8_model

def dataset(path):
    photos, labels = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        photos.extend(np.asarray(Image.open(BytesIO(row["bytes"])).convert("RGB")).transpose(2, 0, 1)
                      for row in batch.column("img").to_pylist())
        labels.extend(batch.column("label").to_pylist())
    return torch.from_numpy(downsample(np.stack(photos)).astype(np.float32)), torch.tensor(labels)

def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        return sum(int((net(inputs).argmax(1) == targets).sum())
                   for inputs, targets in zip(x.split(512), y.split(512))) / len(x)

torch.set_num_threads(4)
torch.manual_seed(20261202)
x, y = dataset(data_root / "cifar10-train.parquet")
shuffle = torch.randperm(len(y))
val, train = shuffle[:4000], shuffle[4000:]
net = build_model()
best = accuracy(net, x[val], y[val])
print(f"Initial validation: {best:.4f}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=0.00015)
checkpoint = output_dir / "cifar_retrained.pt"
for epoch in range(60):
    net.train()
    for idx in train[torch.randperm(len(train))].split(256):
        inputs, targets = x[idx], y[idx]
        mirror = torch.rand(len(idx)) < 0.5
        inputs[mirror] = inputs[mirror].flip(-1)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(inputs), targets).backward()
        opt.step()
    scheduler.step()
    val_accuracy = accuracy(net, x[val], y[val])
    if val_accuracy > best:
        best = val_accuracy
        torch.save(net.state_dict(), checkpoint)
    print(f"Epoch {epoch + 1:2d}, validation {val_accuracy:.4f}, best {best:.4f}", flush=True)

net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
net.eval()
test_x, test_y = dataset(data_root / "cifar10-test.parquet")
params = make_int8_model(net, x[train[:2048]].numpy())
logits = np.concatenate([forward_int8(batch.numpy(), params) for batch in test_x.split(256)])
print(f"TEST_FLOAT={accuracy(net, test_x, test_y):.6f} TEST_INT8={(logits.argmax(1)==test_y.numpy()).mean():.6f}", flush=True)

trainer.HEADER = str(output_dir / "cifar_retrained_int8.h")
first, activations = forward_int8(test_x[:24].numpy(), params, want_layers=True)
trainer.export_header(params, test_x[:24].numpy(), test_y[:24].numpy(), first, activations)
