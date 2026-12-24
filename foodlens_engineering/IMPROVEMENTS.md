# FoodLens 验证集改进与复验

本轮从归档提交 `683351e` 继续开发。保留任务一 A（整体特征 + GRU）、B（网格 + Transformer 编解码器）及任务二的 Hybrid、微调 Qwen 两条独立路线。集成结果单列。训练目标、推理策略可以变，课程划分、规范 JSON、四项文本指标、名称精确匹配和全样本误差口径保持不变。

## 验证结果

下表为已有模型预测的离线开发集回放。筛选时比较过不同票数、候选池、数量估计与克重组合，最终采用自适应方案。候选推理成本高于单模型。未运行新权重训练或重新评测 Test。

| 任务与输入 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
| --- | ---: | ---: | ---: | ---: |
| 描述，512 张，原 B | 0.04863 | 0.11251 | 0.27826 | 0.36215 |
| 描述，512 张，五路重排 | 0.05009 | 0.11355 | 0.28089 | 0.38628 |
| 营养 JSON，414 张，单路 F | 0.63383 | 0.43223 | 0.78427 | 0.61698 |
| 营养 JSON，414 张，五路融合 | 0.63483 | 0.43398 | 0.78967 | 0.73023 |

| 营养验证指标 | 单路 F | 五路融合 |
| --- | ---: | ---: |
| 食材 Micro-F1 | 0.50895 | 0.52212 |
| 食材样本平均 F1 | 0.57491 | 0.58102 |
| 精确率 / 召回率 | 0.52285 / 0.49578 | 0.54867 / 0.49803 |
| TP / FP / FN | 881 / 804 / 896 | 885 / 728 / 892 |
| Schema 合格率 | 99.28% | 100% |
| 总重 MSE（g²） | 8289.24 | 6565.13 |
| 热量 MSE（kcal²） | 23868.79 | 19908.52 |
| 蛋白质 MSE（g²） | 149.13 | 128.04 |
| 脂肪 MSE（g²） | 116.51 | 97.40 |
| 碳水 MSE（g²） | 121.43 | 92.58 |
| 匹配食材重量 MSE（g²） | 1330.40 | 1217.80 |
| 并集食材重量 MSE（g²） | 2324.15 | 2273.04 |

同一组 512 张描述图中，出现重复三元组的预测从 175 条降至 136 条。五路营养融合在 408 张图上有全部五路有效来源，其余 6 张保留可用来源。正式计算保留全部 414 张图。食材重量的匹配与并集分母跟随预测改变，需同时看漏报、误报。整餐总量误差没有改变样本分母。

按图片配对重采样 5,000 次，种子 42。描述 CIDEr-D 差值 +0.02413，95% 区间 [+0.00584, +0.04238]。食材 Micro-F1 差值 +0.01317，区间 [+0.00172, +0.02458]。五项整餐 MSE 差值的区间均小于零。CIDEr-D 保持同一份参考文档频率。区间不覆盖开发时选择方案带来的偏差或跨训练种子的波动，不能当作独立测试结论。

## 先确认哪些结论有证据

- 历史 Caption B 在完整测试集上的 CIDEr-D 为 0.3233。512 张验证图是按类别抽取、反复开发的子集，有不同的参考文档频率，不能直接与 0.3233 比增幅。
- 从历史最后一轮 1,993 张验证预测统计，A、B 分别有 36.0%、30.4% 的描述重复过三元组，参考描述为 2.8%。把类别中的下划线换为空格、按工程分词后检查完整词组，A、B 的类别词组出现率为 10.1%、22.3%，参考为 77.8%。这项诊断会漏掉同义词，不能解释成分类准确率。
- 旧 A 的 ResNet18 全程冻结，Hybrid 只复制 visual.features，未迁移学到的语言解码或投影参数。逐张量对照 Caption A/B 的 best.pt、Hybrid 的 best.pt 和 last.pt、B 的 CIDEr + Entity 第 100 步权重，五者各 100 个 CNN 参数及 BN 统计张量均与预训练初值相同（排除计数器）。新的 visual 配置在第 2 轮开启 layer4 梯度，保持 BN 统计固定。A/B 训练增加 512 类辅助分类损失（权重 0.2），类别表只从 Train 拟合，验证和推理仅使用图像。是否提高单模型指标仍待实训。
- 任务二旧 F 指 L1 微调后用 P2 推理。在 78 张单食材图和 171 张至少五种食材图上，Micro-F1 分别为 0.701 和 0.460。历史 Hybrid 解码按类别 ID 递增，早期选错可能排除较小 ID。新配置增加图像多标签分支，类别分数参与解码，辅助损失独立监督整张图。五项整餐回归损失改为按训练标准差归一化的 65% Smooth L1 与 35% MSE。保留条目重量和整餐重量独立输出，验证标注中两者绝对差均值为 18.46 g。
- 原始 A 的等步数 Test 比较中，CE 续训、SCST 的 CIDEr-D 分别为 0.2412、0.2407。B 的 1,000 步两组筛选也未超过原始 B。新 paired 方案从同一新 B 检查点开始，两组均重建优化器、冻结骨干、停用分类损失并各训练 3×100 步。SCST 权重 0.02 是待验证的保守选择，依据是历史 CIDEr 分支的策略梯度远大于 CE 梯度。抽样使用独立随机流。比较相同步数和未续训基线，保留负结果。不能把重排收益全部归因于强化学习。
- 旧训练目录的 validation_predictions.jsonl 始终来自最后一轮。新训练同时保存 best_validation.json 和 best_validation_predictions.jsonl。归档中 Hybrid 最佳轮为 13，当前离线融合实际用的是第 18 轮，复验对应 last.pt。

## 无 GPU 时复现

从 foodlens_engineering 目录使用 Linux 项目环境。需要已归档的 required-20261125-accelerated、prompt-lora-stage4、b-scst-screen-v1、scst-eta-screen-v2 和 scst-reward-screen-v1。下列路径适用于服务器的独立工作区。新机器上替换为数据和归档实际位置。新运行要换输出目录。

```bash
export PATH="$PWD/../../venvs/foodlens/bin:$PWD/../../venvs/java/bin:$PATH"
export TORCH_HOME="$PWD/../../cache/torch"
export FOODLENS_METEOR_TIMEOUT=420
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1"
A=../../FoodLens/foodlens_engineering/artifacts
DATA=../../FoodLens/data
OLD="$A/required-20261125-accelerated"
python -m scripts.check_visual_transfer --initial ../../models/resnet18/resnet18-f37072fd.pth "$OLD"/caption-{a,b}/best.pt "$OLD"/hybrid-transfer/{best,last}.pt "$A/scst-reward-screen-v1/cider-entity/checkpoint-100.pt"
python -m scripts.replay_validation --archive "$A" --data-root "$DATA" --out artifacts/replay-01
python -m scripts.paired_validation --archive "$A" --data-root "$DATA" --replay artifacts/replay-01
python -m scripts.judge_validation --archive "$A" --out artifacts/judge-materials-01
```

任务一使用原 B 和四种奖励各第 100 步的生成结果。每张图按 CLIPScore 减去 0.03 × 重复三元组指示量排序。归档回放只提取图文相似度值，线上路径直接从 RGB 与候选描述计算，不向模型传入参考文本、类别或实体匹配结果。CLIP 参与选择，不用 CLIPScore 自证效果。

任务二对 C、D、E、F（两个 LoRA × 两个提示词）和 Hybrid 的完整预测按 ID 对齐。每路同名合并后只投一票。三票及以上保留，至少两票的弱共识项按支持度和估计份量补到平均预测数量，非空分歧时优先最高票候选。食材重量用中位数，最多两票时在中位数与按支持率加权的估计之间取中点。整餐五维取可用输出均值，总重取整克，与全部训练标注的计量精度一致。无有效来源保留失败行。四路 Qwen 输出高度相关，不能视为四次独立模型训练。

## GPU 上按优先级执行

下面的命令省略 `--execute` 时只打印计划。每个阶段独立创建新目录，记录命令、日志和状态。使用当前机器的归档需要保留 Qwen 协议中绑定的本地模型路径。caption 阶段使用原版 CLIP ViT-B/32 权重，版本见 scripts/scst_reward_screen/clip-revision.json。所有命令都在验证集上比较，不自动运行正式 Test。

```bash
python -m scripts.validate_improvements caption --archive "$A" --data-root "$DATA" --out artifacts/cap-01 --execute
python -m scripts.validate_improvements judge --archive "$A" --data-root "$DATA" --out artifacts/judge-01 --execute
python -m scripts.validate_improvements visual --archive "$A" --data-root "$DATA" --out artifacts/visual-01 --execute
python -m scripts.validate_improvements paired --archive "$A" --data-root "$DATA" --visual artifacts/visual-01 --out artifacts/paired-01 --execute
python -m scripts.validate_improvements nutrition --archive "$A" --data-root "$DATA" --out artifacts/nutrition-01 --execute
```

1. caption 重新生成 5 路候选，比较完整 1,993 张和排除开发子集后的 1,481 张。后者仍属于历史验证集。确认是否值得承担五路生成和 CLIP 的额外延时。
2. judge 使用固定种子抽取 60 张图，盲评 A、B、B 的 CIDEr + Entity 第 100 步共 180 个候选。程序支持直接计算与传统指标的 Spearman 相关性，按图片聚类重采样。检查失败率、有效对数、未定义的相关系数和置信区间。人工评分表仅是模板，只有两位独立评分者真正填写后才能分析人评一致性。
3. visual 先训练 B 和 A，再将 B 的视觉参数迁移到 Hybrid。优先检查最佳轮、验证集 F1 和各维 MSE，不能只凭训练 loss 选方案。paired 单独检查 RL 的边际贡献。
4. nutrition 是对存量模型的全流程复验。若只需验证已有输出，CPU 回放即可。汇报时并排给出 Hybrid、Qwen 和集成；列明推理次数。正式测试前固定模型、提示词、解码、融合规则和随机种子，保留历史测试已使用的事实。
