# 道路复算所需第三方数据

研发包只保存程序、模型、清单、标注和参考结果，不保存以下大体积原始数据。调用方按相同版本和相对路径准备 `--data-root`。

| 数据 | 版本与用途 | 取得位置 | 包内所需相对路径 | 复算程序 |
|---|---|---|---|---|
| MIO-TCD | MIO-TCD-Localization `train`，开发集 108 张 | 项目原始数据目录中的 `epv32_vehicle_resolution_router_20261205/mio-official.tar` | `mio-official.tar`，或用 `--mio-tar` 指定 | `compare_combinations.py --dataset dev` |
| TrafficNight | 项目既有 44 张夜间车载图及修正标注 | [官方项目](https://github.com/AIMSPolyU/TrafficNight) 与项目归档 | `traffic/photos/*.JPG` | `compare_combinations.py --dataset dev` |
| BDD100K | Detection 2020 `det_val.json` 与对应 JPEG；15 张确认无车回看图 | [Detection 2020 标注镜像](https://www.kaggle.com/datasets/andreaperini/bdd100k)、[官方 100K 图像](http://128.32.162.150/bdd100k/bdd100k_images_100k.zip) | `bdd_images/*.jpg` | `compare_combinations.py --dataset bdd_final` |
| DroneVehicle-Night | 作者 ScienceDB V2；18 张确认无车回看图 | [项目](https://github.com/bsfsf/DroneVehicle-Night)、[数据 DOI](https://doi.org/10.57760/sciencedb.32435) | `dronevehicle_night/empty_candidates/{test,train,val}/*.jpg` | `compare_combinations.py --dataset dronevehicle` |
| UAVDT | 官方 M test 图像与 `GT/*_gt_whole.txt`；5 张回看图、50 框 | [官方项目](https://sites.google.com/view/daweidu/projects/uavdt) 与项目归档 | `uavdt_images/*.jpg` | `compare_combinations.py --dataset uavdt` |

BDD 回看组的标注文件为 65,897,652 B，SHA-256 `1a1b42ff519fce67b03daf41c0122c81bc31452e333b7ccb956a0a5fd72ac04c`。逐图来源、哈希和用途见 [第 11 天数据清单](../day11_independent_night/sources.csv) 与 [images.csv](../day11_independent_night/images.csv)。

程序按清单中的文件名读取，不依赖原始下载时的绝对路径。MIO tar 只解出本次需要的帧到 `--work-dir`。原始数据不得放入研发包，避免把第三方大数据重复打包。
