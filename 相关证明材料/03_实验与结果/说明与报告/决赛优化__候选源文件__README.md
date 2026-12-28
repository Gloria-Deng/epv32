# 硬件上运行的程序怎样生成

这份目录供现场追问时查看生成的 C 程序。20 种配置与源文件对应（版本对应.csv）对照同一个构建入口（../../../../02_验证与工具/tools/finals_build.ps1）。正式修改在 AutoTile 代码生成（../../../../02_验证与工具/tools/autotile/codegen.py）、分块选择（../../../../02_验证与工具/tools/autotile/search.py）、输入与镜像处理（../../../../01_设计源码/sw/bench/board_demo.c）和常驻程序构建（../../../../02_验证与工具/flow/pynq_z2/build_resident.py）。

| 要看哪件事 | 位置与差别 |
|---|---|
| 第二层读取 | 原程序（row.c）、4×2（4x2.c）、4×4（fixed.c）。4x4 和 fixed 的卷积代码相同，后者按既有硬件要求放置权重。 |
| 首层按位置展开 | 3×3（3x3.c）、6×3（6x3.c）、3×6（3x6.c）、6×2（6x2.c）、2×6（2x6.c）。保持第二层 4×4，比较寄存器占用与权重读取。 |
| 处理 RGB 输入 | 仅融合（fuse.c）、成组读取（packed.c）、成组读取与融合（packf.c）、展开 2 次（pack2.c）、展开 4 次（final.c）、展开 16 次（pack16.c）。 |
| 现场程序 | final.c（final.c） 对应首层 6×3、第二层 4×4。pack4 与 final 使用同一份卷积源码。按字整理镜像和分差由外围 C 程序控制，mir1、mir2、mir4、mid 也沿用这段卷积。 |

每种配置的文件来自构建输出下的 `shared/src/autotile_cifar10_int8.c`。同级只摘录公共头文件便于读代码。复现完整程序请从压缩包中打开 PowerShell 7，在激活评估环境并安装交叉编译工具后运行。

~~~powershell
pwsh -File 02_验证与工具/tools/finals_build.ps1 -Work $w -AllCandidates
~~~

`$w` 指定新的短路径。查看 逐层实测（../../../results/finals/conv1/README.md） 中的程序字节、静态占用与栈峰值，或直接读重新编译比较（../解压复核/最终程序逐字节比较.csv）。
