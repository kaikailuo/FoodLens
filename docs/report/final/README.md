# FoodLens 结题材料

**12 月 29 日答辩稿**　[双分支系统 28 页 PPT](defense-20261229/FoodLens-S3.pptx) · [逐页结果来源与可编辑图稿](defense-20261229/README.md) · [补充实验](../../experiments/20261228/README.md)。以下讲稿、放映 PDF 和页码说明对应原版幻灯片。

**后续补充**　[组内交接与新实验口径](../../experiments/4090d-20261225/README.md) · [23 页模型逐幕拆解](model-walkthrough/FoodLens-Architecture.pdf) · [八幕对应的改动位置](model-walkthrough/README.md)。正式报告与原版幻灯片仍采用 12 月 23 日的正式结果。

[结题报告 Markdown](FoodLens.md) · [报告 PDF](FoodLens.pdf) · [五页图册](FoodLens-Figures.pdf) · [答辩 PPT](slides/FoodLens-Story.pptx) · [投影 PDF](slides/FoodLens-Story.pdf) · [逐页讲稿](slides/Talk.md) · [答辩问答](slides/QA.md)

花椰菜旁多了一份胡萝卜，模型能估准整餐多出的热量吗？报告第六章从相邻训练标注构造差值监督，第七章分开考察单图回归、两餐增量和完整系统。答辩第 1–25 页为主讲，第 26–37 页供追问时使用。图册把误差算例放在网络结构之前，适合配合第 14–21 页讲解。

| 报告插图 | 要核对的内容 | 可编辑源文件 |
| --- | --- | --- |
| [图 1](figures/teaser.pdf) | 牛肉饭描述与花椰菜加胡萝卜来自两套数据。59.0 kcal 是两条训练标注的热量差 | [teaser.tex](figures/src/teaser.tex) |
| [图 12](figures/carrot.pdf) | 30 对仅新增胡萝卜的训练记录有 27 个不同坐标 | [carrot.tex](figures/src/carrot.tex) |
| [图 13](figures/quantitynet.pdf) | 同一预测器训练时比较两餐，推理时只看单图 | [quantitynet.tex](figures/src/quantitynet.tex) · [计算关系](figures/src/architecture.json) |
| [图 14](figures/intuition.pdf) | 两组假设预测的单盘绝对误差相同，增量误差分别为 0 和 40 kcal | [intuition.tex](figures/src/intuition.tex) |
| [图 15](figures/validation.pdf) | 239 对验证记录中，两组种子均改善 79 对，均退步 63 对，方向不同 97 对 | [validation.tex](figures/src/validation.tex) |

## 复核实验

[实验版本和方法](evidence/method.md)记录服务器代码提交、配置和数据指纹。[完整指标](evidence/full_metrics.md)与[验证集增量分析](evidence/increments/README.md)保留了复核所需的汇总和残差。表 12 为单图消融，表 13 为归档验证预测的事后配对分析，表 14 为 506 张测试图上的完整系统比较。验证集中没有仅新增胡萝卜的图对。

以下命令从仓库根目录运行。第一条仅用 Python 标准库，第二条另需 NumPy。两条都能在没有课程数据和模型权重的检出中运行，不会启动训练或推理。

~~~powershell
python -X utf8 docs/report/final/evidence/verify.py
python -X utf8 docs/report/final/evidence/increments/verify.py
~~~

本地按[数据说明](../../../data/README.md)放好原始标注后，还能核对文件哈希、训练配对计数、验证配对位置和图中的案例。

~~~powershell
python -X utf8 docs/report/final/evidence/check_pairs.py data/annotations/train.jsonl
python -X utf8 docs/report/final/evidence/increments/verify.py data/annotations/val.jsonl
~~~

## 构建报告

正文维护在 [FoodLens.md](FoodLens.md)，封面字段在 [metadata.tex](XeLaTeX/metadata.tex)。使用 Python 3.10 以上、PowerShell 和带 ctex 的 TeX Live。将 XeLaTeX 加入 PATH 或设置 `TEX_BIN`。模板和字体许可见[模板署名](TEMPLATE_CREDITS.md)与[字体目录](XeLaTeX/fonts/)。

~~~powershell
& .\docs\report\final\build.ps1
~~~

[构建脚本](build.ps1)将 Markdown 转为摘要和正文，调用 XeLaTeX 两次，在本目录的 `build/` 下生成 `FoodLens.pdf`。确认分页和引用后，用同一命令追加 `-Publish` 更新正式 PDF。常规编译直接读取已提交的 17 张 PDF 插图。Markdown 使用同名 PNG。

## 重绘核心插图

五张图使用 XeLaTeX、TikZ、Arial 和微软雅黑。[图片目录](figures/src/images/)只含这些图用到的示例。牛肉饭对应 Food-500 Cap 验证图 69f807de，文件名以 d 开头的照片对应课程膳食训练集的 dish ID，v1、v2、v4、v5 对应原验证标注的第 1、2、4、5 行。图片来源与使用范围沿用[课程数据说明](../../../data/README.md)。

仅在图表数据变化时运行以下两条命令，分别更新图 12 和图 15 的坐标与案例标注。第二条需要 NumPy。

~~~powershell
python -X utf8 docs/report/final/figures/src/plot_data.py
python -X utf8 docs/report/final/evidence/increments/plots.py
~~~

在 `docs/report/final/figures/src/` 中运行下列命令可重绘图 13。示例使用 Poppler 导出 PNG。其他四张图使用表中对应的文件名。先运行一次报告构建以创建 `build/` 目录。

~~~powershell
xelatex -halt-on-error -output-directory=../../build quantitynet.tex
pdftoppm -singlefile -png -scale-to 2480 ../../build/quantitynet.pdf ../../build/quantitynet
~~~

检查后将 PDF 和 PNG 复制到上一级 `figures/` 替换同名图，再从相同工作目录执行 `xelatex -halt-on-error -output-directory=../../build atlas.tex`。核对后用 `build/atlas.pdf` 更新 [FoodLens-Figures.pdf](FoodLens-Figures.pdf)，再构建正文。
