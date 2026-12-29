# 视觉分支和生成辅助的复算说明

## 如何复跑

在 FoodLens 工程目录 `foodlens_engineering` 激活原环境后，选择空目录。脚本首轮不读验证标注，仅生成预测。评价入口另见整包复现说明。

```bash
# 激活原 Linux GPU 环境
RUN=artifacts/replay-$(date +%Y%m%d-%H%M%S)
python -m unittest discover -s tests -p 'test_supp_fusion.py' -v
bash scripts/supp_fusion.sh "$RUN" cpu
# 与其他训练错峰，使用唯一空闲 GPU
bash scripts/supp_fusion.sh "$RUN" gpu
```

执行 shell 脚本时，为下表的名称加上 FOODLENS_ 前缀即可覆盖路径，例如 FOODLENS_BASE。首次尝试替换投票时，服务器预设的 BASE 指向上级目录，读取 RGB 清单失败。改为独立前缀后重新运行，失败进程没有写出任何预测。与归档相同的目录布局可直接使用默认值。

| 变量 | 所需内容 |
|---|---|
| BASE | rgb-20261223。含 locked-rgb、nut-neural、nut-large、nut-multi 和 large |
| LOOP | loop-20261223。含 meal-original、meal-extra、quant-difference、ing-standard、ing-local 和 recipes2 |
| PREVIOUS | all-4090-20261223-1233。含 nutrition 下 C、D、E、F 和 visual/hybrid 最佳验证预测 |
| NOVEL | 两个附加视角的特征文件夹。可以指向这次留在服务器的 server-only/novel |
| DATA | 任务数据根。只有匹配训练需要其中的 annotations/train.jsonl |

独立复算 S3 只需清单、V4 缓存和差值监督 QuantityNet 缓存。以下命令中的 BASE 和 LOOP 指向上表目录。

```bash
python -m scripts.supp_fusion_minimal --manifest "$BASE/locked-rgb/nutrition-val.jsonl" \
  --portion "$LOOP/meal-extra" --quantity "$LOOP/quant-difference/quantities.json" \
  --out "$RUN/S3_check.jsonl"
cmp "$RUN/S3_check.jsonl" "$RUN/fusion/predictions/S3.jsonl"
```

单独执行时没有载入旧 MealHead、V3、Hybrid 或 Qwen 的任何预测。414 条输出与整套消融脚本中的 S3 逐字节一致。整套脚本额外校验历史协议涉及的文件，包括从未启用的辅助头 ing-standard、ing-local。这些校验不计为部署依赖。直接读 RGB 的示例见 `scripts/supp_rgb_bench.py`。

## 预测键和规则

- `protocol.json` 对应 116 组主比较、交叉比较和分母敏感性分析。原系统 S0 逐字节匹配历史 `recipes2/base_recall.jsonl`，SHA256 为 `2f99785095af18271d6b9f3457c9e0a5252c5bcb76d4c68366825910eaf60cda`。
- A1 至 A15 的分支依次为 1、2、3、4、12、34、123、124、134、234、1234、13、14、23、24。各组合保留对应的原权重 0.15、0.15、0.30、0.40，再除以保留权重之和。V1 的两套模型还使用了 CLIP，因此比较 V1 与 V2 时同时改变了编码器组成和网格规模。
- `pure` 和 `five` 只用 0.18 阈值，允许空清单并计分，前者关闭两项生成辅助，后者保留五路。对应的 `visual` 和 `system` 恢复原筛选下限。至少输出一项，并保留通过阈值的所有食材或预测数量乘 0.75 后按 Python round 取整的项数，取两者较大值。数量只来自仍在组合内的 PortionNet，按原权重单独归一化。只有旧 MealHead 时，以该组合的视觉概率之和估计数量，投票不参与数量估计。
- 除 S3、S4 外，所有本页食材对照的五项整餐值固定为 V1 和 V2 各 17.5%，另加差值监督 QuantityNet 的 65%。即使某项对照的食材预测只用 V4，仍需旧 MealHead 给出整餐值。S3、S4 单用差值监督 QuantityNet。独立热量 MSE 在原始浮点输出上为 6756.0755，按项目 JSON 一位小数交付后为 6756.3689 kcal²，报告用后者。整餐重量沿用原项目先 round 至整数克。
- `Full` 表示四路视觉食材，`V4` 表示四视角 PortionNet。C、D 是第一套 Qwen LoRA 的 P0、P2-Completion，E、F 为第二套的对应提示。H 表示原 Hybrid V2。B0 两项辅助都关，B1 只开 H，B2 后缀指定一个 Qwen，B3 使用 CDEF，B4 为后缀对应 Qwen 加 H，B5 为全部五路。C0、C1、C2、C3 依次为两项都关、只投票、只修正克重、两项都开。
- 得票率为某食材的有效支持条数除以启用的路数。C、D、E、F 分别有 2、2、1、2 条截断解析失败，H 没有。这些条目无投票，仍占分母。后缀 `div5` 统一将分母固定为 5，不启用的来源按弃权计，克重中位数只取有效支持值。B0 取原视觉分数。
- 开启投票时，选材分数为 0.92 倍视觉概率加 0.08 倍得票率。开启克重修正时，生成模型中位数占 0.20 倍得票率，其余取视觉克重。最终再乘以 0.55 加 0.45 倍选材分数，最低 0.1 g。即使关闭中位数修正，投票依然会经选材及缩减系数改变克重误差。
- `heads.json` 对应 V3、V4 各三个种子和三个 S4 组合。S4 后缀为 PortionNet 种子，按原配置顺序与 QuantityNet 配成 (42, 2026)、(123, 123)、(777, 777)。123 只用 SigLIP2，另两对用 DINOv2 和 SigLIP2。三种子之间包含特征来源差异。单图毫秒数只测预归一化特征上的 CPU 预测头，预热一次，三次完整验证前向取中位数，批量 64。它不包含 RGB 编码、读取、融合或 JSON 输出。
- `view_swap.json` 记录固定训练权重，仅改变推理视角的交叉对照。V3_on4 在两个常规视角上增加居中镜像和旋转细节图，V4_on2 只保留两个常规视角。使用训练时保存的归一化统计。`avg` 在选材前先平均三份概率、克重和数量。单种子成绩的算术平均另见 seed_summary.csv。
- `encoder_match` 是单独的匹配重训。配对的四视角 PortionNet 保持相同张量维度、初始权重、数据、随机种子、训练步数与学习率计划。SigLIP2 对照把标准化后 DINOv2 对应的 2048 个全局通道和 1024 个局部通道置零。恢复时只加载 SigLIP2 验证特征，并按形状补零。保留等宽投影使比较集中于特征信息，不据此估算裁剪输入层可省的参数。原 `loop_formal_meal.normalize` 不识别新增的遮蔽标志，复算该组权重须使用 `scripts.supp_fusion_match.replay_checkpoint`。
- `matched` 仅存已中止的 CPU 试跑记录。首个种子第 10 轮耗时 92.97 秒，未到固定的 44 轮，不计入结果，也未用其参数初始化后续训练。
- `transfer_vote.json` 单独检查新训练的 T4 能否替换原 Hybrid 作为辅助。原 C、D、E、F 固定，第五路改用一个 T4 种子的最佳模型自由预测，启用原投票、克重修正和保底规则。每个种子独立跑一次，各自得到 Full 和 V4 两份结果。下游统计对三个得分取均值，不把三份 T4 预测融合。在迁移实验完成后执行 `bash scripts/supp_fusion.sh "$RUN" transfer`。

## 文件核验

`candidates.csv` 保留所有方案名与 SHA256，其中 same_predictions_as 表示首个逐字节相同的方案。S0、Full_B5、Full_C3 与 A11_system 等是同一干预在不同对照中的重复入口，不能把它们当作独立证据。执行 `python -m scripts.supp_fusion_index "$RUN/fusion"` 可重查哈希和 414 个 ID 的顺序。

`encoder_match.log` 中通用训练函数打印双编码器的槽位顺序，遮蔽组也保留这两个槽位。每个种子后有一行带 dual 或 sig 的实测摘要。核对 `encoder_match/*/meta-*.json` 的 replayed_from、max_abs_reload_diff 和初始参数哈希与训练后 RNG 哈希，可以确认用于恢复预测的真实输入及一致性。时长 seconds_train 是原训练函数第 44 轮末尾秒数，seconds_incl_restore_predict 加入模型构建、保存、读回与一次预测。显存峰值从归一化之后重置，包含驻留的训练与验证特征，不含首次编码 RGB 的时间与显存。
