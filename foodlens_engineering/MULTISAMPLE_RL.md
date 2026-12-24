# FoodLens B 多采样 SCST 与 RLOO

## 结果摘要

| 续训方法 | RL 权重 | 第 100 步 | 第 200 步 | 第 300 步 |
|---|---:|---:|---:|---:|
| CE 续训 | 0 | 0.41378 | 0.41381 | 0.40749 |
| 单采样 SCST | 0.02000 | 0.41465 | 0.41840 | 0.41108 |
| 四采样 SCST | 0.02000 | 0.41422 | 0.41061 | 0.40838 |
| RLOO | 0.02000 | 0.41301 | 0.41584 | 0.40797 |
| 四采样 SCST，校准权重 | 0.03240 | 0.42037 | 0.41610 | 0.40371 |
| RLOO，校准权重 | 0.05650 | 0.41903 | **0.42124** | 0.41735 |

表中为验证集 CIDEr-D，起始 B 为 0.41823。固定权重 0.02 时，两种新方法在三个同步数检查点均低于原单采样 SCST。训练集校准后的 RLOO 在第 200 步得到最高点估计，相对起始 B 为 +0.00300，配对 95% 区间为 [−0.01081, +0.01787]。相对同期单采样 SCST 为 +0.00284，区间为 [−0.00721, +0.01278]。相对同期 CE 为 +0.00742，区间为 [−0.00292, +0.01811]。第 300 步所有续训组均低于起始 B。

校准 RLOO 第 200 步的 BLEU-4、METEOR 和 ROUGE-L 分别为 0.05868、0.12088 和 0.28717。重复三元组的预测由起始 B 的 582 条降到 575 条，截断由 52 条降到 41 条。所有评估均保留全体 1,993 张图，失败数为零。本轮只有一个训练种子，校准组同时改变采样方式及损失权重，验证选优和多重比较也会影响结果。尚无充分证据说明更换算法能稳定改善起始 B 或原单采样 SCST。

四组均完成 300 步，每组 19,200 条采样记录。每一组与单采样 SCST 的训练 ID 顺序相同，覆盖 4,370 个不同训练 ID。四组的最佳与末步共 8 个检查点各有 120 个视觉骨干参数及状态张量保持不变，65 个描述模块张量发生变化。全套 138 项测试通过。

## 实验设计

本轮接续 `9575ff5` 的验证实验，起点为新版 Caption B 第 26 轮的 `visual/b/best.pt`。监督训练曾解冻 ResNet18 的 layer4。所有续训重新冻结整个 ResNet18，停用辅助分类，重新初始化 AdamW，更新网格投影、词嵌入、Transformer 编解码器和输出层。训练集 17,758 张，完整验证集 1,993 张。全程没有读取 Test 参考作为训练、校准或选模输入。

每步 16 张图，每张图从当前模型独立采样 4 条描述。奖励为采用固定训练集文档频率的 CIDEr-D。多采样 SCST 对同图 4 条描述共用一次贪心解码得分。RLOO 对第 i 条描述使用其余 3 条奖励的算术平均值作为基线，不进行组内标准差归一化。实现见 [策略损失](foodlens/scst.py) 和 [训练器](foodlens/training.py)。方法参考 [Rennie 等，2017](https://arxiv.org/abs/1612.00563) 与 [Luo，2020](https://arxiv.org/abs/2003.09971)。

每条序列的对数概率求和，包含 EOS 并排除之后的 PAD。策略损失为负的奖励差乘以序列对数概率，奖励差停止梯度，在 16 × 4 条描述上取均值。CE 仍在 16 张图的监督目标上按非 PAD 词元取均值。总损失为 `(1 − η) CE + η RL`。配置沿用 `scst_weight` 指代两种方法的 η，训练日志中的 `loss_parts_batch_mean.scst` 统一表示未加权的策略损失，具体方法由 `run.json` 中的 `method` 标识。`samples_per_image` 默认为 1，RLOO 要求至少 2。旧单采样配置保持可用。多采样日志按图片连续排列，`sample_index` 从 0 开始，RLOO 的 `greedy` 为空。

固定权重主对照沿用 η = 0.02。作为敏感性分析，固定起点模型，用相同训练顺序的前 16 批共 256 张训练图，分别测量各方法的策略梯度范数与 CE 梯度范数之比，取批次中位数 q。单采样、四采样 SCST、RLOO 的 q 分别为 16.8293、10.2585、5.7354。设目标比例 `t = 0.02 / 0.98 × 16.8293`，采用 `η = t / (q + t)` 得到 0.032395 和 0.056500。校准不更新权重，不用验证分数挑选 η。该比例只描述裁剪前的起始梯度，无法保证后续参数更新等强。

## 复现

工作目录为 `foodlens_engineering/`。需要 Linux CUDA、工程 Python 环境、Java METEOR、Food500 的冻结清单和图片，以及项目组归档的 `all-4090-20261223-1233` 中的 `visual/b`、`paired/df.json`、`paired/ce_continue` 和 `paired/scst`。数据根目录和归档目录可按实际位置修改。新输出目录不得与旧实验共用。

```bash
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 FOODLENS_METEOR_TIMEOUT=420 OMP_NUM_THREADS=2
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1"
DATA=../data
R=artifacts/all-4090-20261223-1233
OUT=artifacts/multisample-b-rerun
mkdir "$OUT"
common=(--data-root "$DATA" --manifest "$DATA/caption_manifest.jsonl" --initialize "$R/visual/b/best.pt" --df-cache "$R/paired/df.json")
for name in scst4 rloo4; do
  python -m foodlens.cli train "${common[@]}" --config "configs/train_paired_b_$name.json" --out "$OUT/$name"
done
python -m scripts.calibrate_multisample "${common[@]}" --config configs/train_paired_b_scst.json --batches 16 --out "$OUT/calibration"
for name in scst4_matched rloo4_matched; do
  python -m foodlens.cli train "${common[@]}" --config "$OUT/calibration/$name.json" --out "$OUT/$name"
done
python -m scripts.compare_multisample --previous "$R" --out "$OUT"
python -m unittest discover -s tests -v
```

每组 300 步，每 100 步完整验证一次，统一贪心解码，最多 64 个词元。批量、生成随机流隔离方式、学习率 1e-5、梯度裁剪 1.0、BF16 和种子 42 与原对照相同。代码保留所有验证步的逐图分数及预测，并保存最佳和最后一步模型。`comparison.md`、`comparison.json`、`metrics.csv` 和 `paired-deltas.csv` 给出结果。脚本校验奖励基线与训练顺序，检查起点、词表、评价协议、样本 ID 和训练配置，按图配对重采样 5,000 次，固定验证参考文档频率。

## 运行记录

2026-12-23 在 RTX 4090 上使用 Python 3.12.3、PyTorch 2.8.0+cu128、pycocoevalcap 1.2。归档目录为 `artifacts/multisample-b-20261223-v1/`。训练起始权重和源数据对应以下 SHA-256。

| 输入 | SHA-256 |
|---|---|
| Caption B 第 26 轮 | `a951c78445a2b0afea5519439d29a65890c46f61ba44acde313e2f1fdfa08481` |
| 训练与验证清单 | `9d85e824a84a87e3c790dec34e8df8064586d1d368b3dc6d8a0ffc7d8d417485` |
| 训练集奖励缓存 | `9e7474eb2a8a7d6f8238d5c350495c16735b0597f21a2d1609cea4a67e2a571d` |

正式训练代码保存在输出目录的 `training-source/` 和 `training.patch`，对应 `run.json` 的源码指纹。初次独立校准时，BF16 自动混合精度缓存了无梯度的贪心分支权重，导致部分梯度缺失。已弃用该次测量，按正式训练的 CE 优先顺序重新校准，逐项检查参数梯度后才启动校准组。随后将策略函数内的采样前向移至贪心前向之前，以保护单独调用场景。修订后重放 16 个批次，所有校准范数及权重与采用值完全一致。单采样及四个新组的首步损失、梯度范数、采样与奖励日志均逐项一致。
