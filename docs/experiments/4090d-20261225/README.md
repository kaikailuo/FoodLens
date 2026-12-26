# FoodLens 组员交接 · 2026 年 12 月 25 日

**先看[23 页模型图册](../../report/final/model-walkthrough/FoodLens-Architecture.pdf)第 1、2 页，再读[两轮实验摘要](SUMMARY.md)。** 正式报告、答辩 PPT 和讲稿仍按 12 月 23 日的成绩编排。代码和新增证据已经整理到本次交接中。准备答辩和检查数字均可离线完成，无需开机或重训。

## 接下来可以并行做的三件事

| 工作 | 打开这些文件 | 完成标准 |
| --- | --- | --- |
| 结题报告 | [正文](../../report/final/FoodLens.md) · [构建说明](../../report/final/README.md) · [重排对照](tables/test_metrics.csv) | 在表 6 后单列 12 月 25 日复测，在表 13 后补充随机配对对照。表 14 沿用原 506 图。重建并核对 PDF，保留原始对照 |
| PPT 与讲稿 | [可编辑 PPT](../../report/final/slides/FoodLens-Story.pptx) · [讲稿](../../report/final/slides/Talk.md) · [问答](../../report/final/slides/QA.md) · [逐幕图源](../../report/final/model-walkthrough/README.md) | 同步描述复测和局限。图册第 8 页讲十句选一，第 14–17 页讲加菜和推理，第 19–20 页讲差值意义与随机对照。检查投影 PDF、讲稿和 PPT 数字一致 |
| 实验复核 | [第一轮](first-round/SUMMARY.md) · [合并摘要](SUMMARY.md) · [核对脚本](check_summary.py) | 验证下表及样本数。区分单图总量、相邻图增量和整套系统得分。保留同一套预测的整行指标 |

## 哪些数字可以写入答辩

| 范围 | 对照与结果 | 结论边界 |
| --- | --- | --- |
| 描述，历史测试批次 4,938 图 | BLEU-4 0.10618 → 0.10758，METEOR 0.18212 → 0.18284，ROUGE-L 0.37762 → 0.37887，CIDEr-D 1.03945 → **1.05454** | 固定原三个解码器、十候选与原评分，再加视觉岭回归与候选共识。差值 +0.01508，95% 区间 [0.00948, 0.02102]。同批冻结复测，不能称为全新盲测 |
| 营养，正式测试 506 图 | 食材 Micro F1 **72.32%**，整餐重量 MAE **24.68 g**，热量 MAE **38.24 kcal** | 沿用[12 月 23 日记录](../loop-test-20261223/README.md)，12 月 25 日没有再做营养测试 |
| 营养，验证 414 图 | 原版到六视角加校准，重量 MAE 29.18 → 27.80 g，热量 MAE 54.60 → 53.67 kcal | [验证对照表](tables/meal_metrics.csv)中看全体 scaled 对 base。重量变化区间排除零，热量区间跨零。清单和单项克重固定 |
| 加菜，验证 239 对、113 条链 | [真实配对 D 减随机重配 C](first-round/tables/A_increments.csv)的热量增量 MAE 分别为 +0.10、−0.78、−0.51 kcal | 三组区间都跨零。可以解释差值监督的作用，尚不能断言真实邻接稳定优于重配。花椰菜例子的 59.0 kcal 是两条训练标注之差 |

第二轮有[重排](figures/03_caption.svg)与[总量](figures/04_nutrition.svg)两张图，第一轮另有[配对](first-round/figures/01_pairing.svg)和[复杂盘](first-round/figures/02_plates.svg)对照。[换句统计](tables/test_changes.csv)中 647 句改动，418 句上升、227 句下降、2 句持平。其余 4,291 句保持原句。

## 答辩中容易混淆的两处

- **图册第 4 页**　ResNet-18 首轮冻结。第 2 轮起只解冻 layer4，学习率为主学习率的 5%，BN 运行统计保持固定。逐词交叉熵和权重 0.2 的分类损失共同更新 layer4。512 类来自训练集的官方类别字段，分类头推理时可以跳过。验证 CIDEr-D 从 0.32390 升至 0.41823 是组合改动的结果。[训练配置](../../../foodlens_engineering/configs/train_caption_b_visual.json)
- **图册第 5 页**　冻结 DINOv2、SigLIP2，训练描述解码器。菜名来自[独立的分类融合](../../../foodlens_engineering/scripts/rgb_probe.py)，另用 CLIP 特征和 SigLIP2 图文匹配。未继承上页分类头。置信度低于 0.30 则留空，菜名作为解码条件，开头可以自由生成。[提示开关实验](../validation-20261223/README.md)

## 干净检出后的复核

在仓库根目录，使用 Python 3.10 或以上版本运行以下命令。只依赖标准库，核对汇总表的分母、主要差值、区间方向和换句数，不重新计算逐图评分或拟合区间。

```sh
python docs/experiments/4090d-20261225/check_summary.py
```

最后一行应为 `Aggregate checks passed.`。模型代码的新增测试在[工程环境](../../../foodlens_engineering/README.md)中运行。

```sh
cd foodlens_engineering
python -m unittest discover -s tests -p test_night.py -v
python -m unittest discover -s tests -p test_refine.py -v
```

本机 Windows 验证覆盖 160 项，155 项通过、5 项 CUDA 用例跳过。排除了依赖 Linux 文件锁的两套调度测试和三个评审用例。服务器归档记载 Linux 4090D 全套 190 项通过。两轮原始调度及浮点求和顺序的修复过程保存在合并包的 TESTS.md。

## 代码、配置与归档

Windows 用户拿到合并包后，把原始压缩包放在项目根的 `outputs/` 中。从仓库根目录使用装有 NumPy 的 Python 3.10 以上环境运行 `python docs/experiments/4090d-20261225/verify_archive.py`。脚本先核验指定的 SHA-256，再在临时目录处理 Windows 的文件排序和换行差异。无需手动解压。Linux 可用下方原始包内命令。

- 服务器起点 `aef6c1b0d1edcad27297b82c9e960e3ca880e2d3`。代码提交 `6323dd45927186ba21fd87dbcd9743b0ae054686` 与两轮完整补丁一致。检出本次交接的组员无需再次套补丁。
- 第一轮涵盖[随机重配](../../../foodlens_engineering/scripts/night_shuffle.py)、[总量训练](../../../foodlens_engineering/scripts/loop_quantity.py)、[迁移对照](../../../foodlens_engineering/scripts/night_transfer.py)及[配置和运行指纹](first-round/configs)。第二轮涵盖[重排](../../../foodlens_engineering/scripts/refine_caption.py)、[封存保护](../../../foodlens_engineering/scripts/refine_locked.py)、[多视角验证](../../../foodlens_engineering/scripts/refine_views.py)及[配置](configs)。保留[运行环境](environment.json)和[原始数据来源](../../../data/README.md)。
- 项目服务器数据盘保留 `foodlens_engineering/artifacts/` 下的 `foodlens-4090d-20261225-173520`、`foodlens-4090d-20261225-191100`。权重、预测、缓存、逐条匿名误差和原始作业日志不进公共仓库。
- 需要复算逐条统计时，向项目维护者领取服务器项目 `outputs/` 下的 `foodlens-4090d-20261225-191100.tar.gz`。SHA-256 为 `275664f39a92492ae40c8f678a3795ef1ddd46392f592ebce0d7176c4d8bb7c1`。解压后在包根目录使用 Python 和 NumPy 运行 `python verify.py`，可复算 25 份表的 6,250 行。BLEU-4 和 Java METEOR 读取归档语料分数。只做离线校验，保留原始冻结和封存状态，不重复运行一次性评分脚本。
