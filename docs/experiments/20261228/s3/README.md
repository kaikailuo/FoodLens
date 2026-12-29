# S3 冻结测试与 S0 对照

[12 表实验工作簿](FoodLens-S3.xlsx) · [验证集选型](../validation/README.md) · [冻结配置](server/freeze.json) · [预测封存](server/S3.sealed.json) · [实测耗时](server/timings.json)

2026 年 12 月 28 日的补充测试。S0 对应 12 月 23 日的[正式系统](../../loop-test-20261223/README.md)。工作簿同时列出验证、训练、测试数据，请按工作表区分样本范围。

## 定稿范围

- 精简方案 S3 复用冻结的 DINOv2-L/14 和 SigLIP2 SO400M/14，一次处理单张 RGB 的四个视图。上支为三个 V4 PortionNet，下支为三个 QuantityNet，最终合并为一份记录。见[原始架构图](../validation/figures/06_architecture.svg)。
- V4 的 42 和 777 使用两种特征，123 只用 SigLIP2。四个视角输出先平均，再等权平均三个头的概率、克重和种数。固定阈值 0.18、数量下限系数 0.75、克重收缩系数 0.45。无生成投票，无生成克重修正。
- QuantityNet 的 2026 和 777 使用两种特征，123 只用 SigLIP2。只用前两个视角，整餐重量、热量、蛋白质、脂肪和碳水全部来自这三个头。历史训练用了差值监督，推理不需要配对图片。未混入 V1 和 V2 的总量输出。
- 以既有权重执行一次原始 RGB 测试，未重训。506 图 S3 的食材 Micro F1 为 71.77%，并集克重 MAE 为 22.32 g，热量 MAE 为 38.79 kcal。比 S0 减少 76.11% 的去重加载参数，热量 MSE 增加 5.69%。差值和区间见[完整配对表](paired_scores.csv)。
- S0 为历史 RTX 4090 封存预测。本次 S3 使用 RTX 4080 SUPER，只有一次批量为 8 的推理计时，无法推出同机加速比例。其余工程量采用补充实验清单。表中参数量包含随加载器读入、未用于视觉前向的文本塔。
- 已沿用历史测试集，不能当作全新外部盲测。曾参与早期提示诊断的 12 张仍计入主表，按冻结名单另报 494 张敏感性分析。所有配置在测试前锁定。只在验证集追加比较 V4 的两两组合，未用测试结果切换配置。

## 配对与复核

[506 图主表](server/paired-506.json)和[494 图敏感性分析](server/paired-494.json)记录服务器对照。[配对表](paired_scores.csv)每组 25 项，S3 减 S0，F1 为 0 至 1 比率。按原顺序进行长度 10 的循环区块抽样，种子 42，5,000 次，取 2.5% 与 97.5% 分位。BLEU-4 和 METEOR 无区间。未校正多重比较。另有[三头验证对照](val_heads.csv)和[缓存分析脚本](val_heads.py)，只覆盖 414 张验证图。

向实验负责人领取 `FoodLens-S3-20261228.zip`，SHA256 为 `fb4f4242b6c02908330f945adc70077dda4789a3f6d5332b040b9981b31f2552`。解压到 `outputs/s3-final-20261228-1315/`，应直接包含 server、archive_S0、source 和 evidence。使用 Python 3.12 与 NumPy，从仓库根运行以下命令。没有任务二数据时省略标注和 --images，仅核验封存、源码、样本和参数量。

```bash
python -B -X utf8 docs/experiments/20261228/s3/verify_test.py data/annotations/test.jsonl --images
```

Windows 已核对 124 项源文件、506 张原图哈希、两组结构化分数和配对表全部 50 行。文本分数读取归档，未在本机重跑 Java METEOR。服务器 Git 基线为 `aef6c1b` 加补充实验代码，原始版本由冻结配置中的文件哈希确定。

## 复跑条件

在 Linux 的 `foodlens_engineering/` 下恢复补充实验目录 `artifacts/supplement-20261228-120919`、同级项目 FoodLens-boost-20261223 的历史缓存、权重、模型及原 Java 环境。[调度脚本](server/run_s3.py)校验指定文件的字节哈希，使用原包快照和 LF 行尾。按冻结、RGB 推理、封存后评分的顺序运行。只在空目录重放，保留历史结果。

```bash
set -euo pipefail
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=2
D=artifacts/s3-replay-$(date +%Y%m%d-%H%M%S)
mkdir "$D"
cp ../docs/experiments/20261228/s3/server/run_s3.py "$D/"
for step in freeze predict score; do
  python -B -u "$D/run_s3.py" "$step" |& tee "$D/$step.log"
done
```
