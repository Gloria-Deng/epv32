# 第二轮全新留出清单

第二轮留出在卡车行冻结候选通过开发门后生成，未用于训练或调参。主评估集为 COCO train2017 中此前未使用的 1,024 张；Open Images 作为补充，但严格规则下卡车仅 3 张合格，不用于卡车统计。

| 留出 | car | cat | dog | truck | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO train round-2 | 256 | 256 | 256 | 256 | 1,024 |
| Open Images round-2 | 128 | 128 | 128 | 3 | 387 |

## 去重审计

- 历史清单共 169 个 CSV、10 个相关 NPZ；累计排除 4,084 个 COCO ID、2,275 个 Open Images ID、6,359 个既往源图 ID。
- Open Images 另排除全部 COCO train/val 的 123,287 个 Flickr 源图。
- 第二轮 COCO 与既往 COCO ID/源图、第一轮 COCO ID/源图交集为 0。
- 第二轮 Open Images 与既往 Open Images ID/源图、第一轮 Open Images ID/源图及全部 COCO 源图交集为 0。
- 两套第二轮留出之间 ID/源图交集为 0；内部无重复 ID、源图或像素完全相同的图片。

COCO train 四类均达到 256 张，无下载失败。Open Images 的 366 个合格 truck 候选经可见度、中心裁剪和异类 crowding 规则后仅 3 张通过，故保留全部 3 张并记录 125 张缺口，不放宽规则。

- [COCO train 清单](coco_train_holdout_round2_manifest.csv)
- [Open Images 清单](open_images_holdout_round2_manifest.csv)
- [排除审计](exclusion_audit.json)

原始 NPZ 位于 `E:/codexproject/epv32_constrained_holdout_round2_20261205/`，不随工程包分发。
