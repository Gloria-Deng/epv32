# 独立留出图片清单

留出数据在候选选择前生成，未读取任何模型分数。脚本为 `02_验证与工具/tools/prepare_cifar_constrained_holdout.py`，固定随机种子 20261205。

| 留出 | 来源 | car | cat | dog | truck | 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| COCO validation | COCO 2017 val | 146 | 68 | 61 | 42 | 317 |
| COCO train | COCO 2017 train | 256 | 256 | 256 | 256 | 1,024 |
| Open Images | Open Images test | 128 | 128 | 128 | 128 | 512 |

COCO validation 严格沿用既有中心裁剪、可见度、主体面积和 crowding 规则；排除既往图片后，四类合格候选只有 317 张，因此保留全部合格图，不凑数。COCO train 与 Open Images 均达到目标数量。

## 去重

- COCO validation 与既往 2,743 个 COCO ID、118,660 个 Flickr 源图 ID 交集为 0。
- COCO train 与既往 COCO ID/源图、COCO validation 留出 ID/源图交集为 0。
- Open Images 与既往 1,280 个图像 ID、1,280 个源图 ID，以及全部 COCO train/val 的 123,287 个源图 ID 交集为 0。
- 三套留出两两源图交集为 0；各套内部图像 ID 和源图 ID 唯一。
- NPZ 与 CSV 行数、ID、源图 ID 一致；图像均为 32×32×3 uint8。

## 文件

- [COCO validation 清单](coco_holdout_manifest.csv)
- [COCO train 清单](coco_train_holdout_manifest.csv)
- [Open Images 清单](open_images_holdout_manifest.csv)

原始 NPZ 与下载缓存位于本机 `E:/codexproject/epv32_constrained_holdout_20261205/`，不随工程包分发。CIFAR-10.2 官方测试已被历史实验反复使用，只作为回顾回归，不称为独立留出。
