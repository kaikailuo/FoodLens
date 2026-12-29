# 任务二的验证集选型与迁移

[答辩速览](DEFENSE_SUMMARY.md) · [实验报告](REPORT.md) · [独立验收](AUDIT.md) · [融合规则](fusion/REPLAY.md) · [原始指标表](metrics/results.csv)

2026 年 12 月 28 日在 RTX 4080 SUPER 上比较 170 项配置，每项保留原顺序的 414 张验证图。其中 159 份预测内容不同。T4 在同结构的 T1 上迁移 Caption B 权重，三种子平均食材并集 MAE 降低 2.04 g。S3 去掉生成分支，保留 V4 和 QuantityNet。此处按缓存选型，直接读 RGB 时有 6 张图的食材集合变化。测试集在本阶段只做完整性核验。

服务器以 `aef6c1b` 加工作区改动运行，按[122 项文件指纹](provenance/sources.json)识别快照。[数据指纹](inventory/data_audit.json)、[历史输入](inventory/files.csv)和[新增权重](inventory/new_weights.csv)标明复现所需版本。环境为 Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 2.3.2、Transformers 4.57.1、pycocoevalcap 1.2 和 Java METEOR。主训练为 T0–T5 各三个种子，T6 是追加的低学习率对照。

## 核验归档

向实验负责人领取 `FoodLens-task2-supplement-20261228-120919.zip`，SHA256 为 `e4c73f49584ecbd14699aff91a5dc86526f280e0340d7a9c00839aa39f496be4`。将包内目录解压到 `outputs/task2-audit-20261228/supplement-20261228-120919/`。在仓库根目录用 Python 3.12 和 NumPy 运行。第一条读取逐图预测和归档分数，不需要模型和数据。第二条另需按[数据说明](../../../../data/README.md)准备任务二数据。两条已在 Windows 验证。

```bash
python -B -X utf8 foodlens_engineering/scripts/supp_metrics.py outputs/task2-audit-20261228/supplement-20261228-120919 --verify
python -B -X utf8 docs/experiments/20261228/validation/verify_raw.py
```

第一条核对 170 项配置、656 行种子汇总和 17,205 个区间。第二条从 70,380 条预测核对结构化指标及关键对照。两者均沿用归档文本评分。原包保留逐图表、模板、运行日志和源码副本。权重与特征另向服务器维护者领取，注意系统盘软链接。

## Linux 服务器复跑顺序

从 `foodlens_engineering/` 启动，先激活原 CUDA 环境，将 Java 加入 PATH，按[融合规则](fusion/REPLAY.md)恢复历史目录及额外视角缓存。可通过 CAPTION_B 和 IMAGENET 指向对应权重。下列为历史执行流程，输出使用新目录。

```bash
set -euo pipefail
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=2
export FOODLENS_NOVEL="$PWD/artifacts/supplement-20261228-120919/server-only/novel"
RUN="artifacts/recheck-$(date +%Y%m%d-%H%M%S)"
mkdir "$RUN"
mkdir "$RUN/provenance"
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p 'test_supp*.py' -v
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p 'test_hybrid_v2.py' -v
CUDA_VISIBLE_DEVICES='' python -m scripts.supp_inventory --out "$RUN" --novel "$FOODLENS_NOVEL"
bash scripts/supp_fusion.sh "$RUN" cpu
bash scripts/supp_train.sh "$RUN" >"$RUN/transfer.log" 2>&1
bash scripts/supp_slow.sh "$RUN" >"$RUN/slow.log" 2>&1
bash scripts/supp_fusion.sh "$RUN" transfer
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 bash scripts/supp_fusion.sh "$RUN" gpu
python -m scripts.supp_rgb_bench --out "$RUN/bench_gpu" --references "$RUN/fusion/predictions"
python -m scripts.supp_rgb_bench --out "$RUN/fresh_rgb" --references "$RUN/fusion/predictions" --n 414 --repeats 1
python -m scripts.supp_transfer_audit "$RUN" --batch-check
CUDA_VISIBLE_DEVICES='' python -m scripts.supp_inventory --out "$RUN" --report-only --verify-heads --novel "$FOODLENS_NOVEL"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.supp_metrics "$RUN" --text all --jobs 2 --require-complete
python scripts/supp_metrics.py "$RUN" --verify
```

训练中断后可沿用同一 RUN 执行 `bash scripts/supp_train.sh "$RUN" --resume`。出图需要[可选依赖](../../../../foodlens_engineering/requirements-supp-report.txt)和中文字体，模板与打包入口只适用于备齐文档的原包副本。
