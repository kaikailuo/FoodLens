# FoodLens 双分支答辩稿

[打开 28 页 PowerPoint](FoodLens-S3.pptx) · [实验与复核入口](../../../experiments/20261228/README.md) · [返回正式报告](../README.md)

归档的是 12 月 29 日保存的答辩稿，含逐页演讲者备注和 9 张内嵌图表。PPTX 为原文件，SHA256 为 `5fd902c79a8bf5a93611f295ec4b263be3ad53b84117a409b24f544dc6dbc5ec`。备注中的 `outputs/` 路径沿用演讲时的本地目录，下表给出仓库对应资料。12 月 28 日生成的放映 PDF 对应较早版本，不能作为本稿的逐页副本。

| 页码 | 可以核对的内容 | 证据 |
| --- | --- | --- |
| 3、7–15 | 十节点在 4,938 张图上的四项指标，第 10 页固定模型比较解码开关 | [十节点](../../../experiments/20261228/caption/README.md) · [四组消融](../../../experiments/20261228/caption/beam/README.md) · [重排复测](../../../experiments/4090d-20261225/README.md) |
| 16 | 左侧杨枝甘露是单张测试图。右侧柱图为 GPT-4.1 mini 在 60 张验证图上的 combined 均分 | [原始盲评](../../../experiments/validation-20261223/openlux.json) · [另一次 Qwen 测试子集盲评](../../../experiments/20261228/judge-delta/README.md) |
| 5–6、17–21、26 | 506 图的 Hybrid、LoRA 与 S3 对照。第 19 页的指令实验使用 414 张验证图 | [中期基线](../../../experiments/midterm-20261202/README.md) · [迁移及选型](../../../experiments/20261228/validation/README.md) · [S3 冻结复测](../../../experiments/20261228/s3/README.md) |
| 22–25、27 | 加菜示例的 59.0 kcal 来自训练标注。独立比较真实配对与随机重配时，增量 MAE 差异区间包含零 | [图对与方法](../evidence/method.md) · [四组训练对照](../../../experiments/20261228/judge-delta/README.md) |

第 26 页的八项领先仅指表内三套系统。同期 S3 的热量 MAE 为 38.79 kcal，12 月 23 日报告采用的 S0 为 38.24 kcal。两版系统的取舍见[配对表](../../../experiments/20261228/s3/paired_scores.csv)。

## 插图与来源

以下 SVG 的配套 PNG 已逐个与 PPTX 内嵌图片核对。文件名前两位对应当前页码，第 3 页图也用于第 15 页。编辑 SVG 后需自行在 PowerPoint 中替换相应图片。

- [系统概览](figures/03-caption-system.svg) · [基线](figures/07-caption-baselines.svg) · [解冻](figures/08-layer4.svg) · [双编码器](figures/09-frozen-encoders.svg) · [菜名提示](figures/11-dish-conditioning.svg)
- [整句奖励](figures/12-scst.svg) · [集成](figures/13-decoder-ensemble.svg) · [重排](figures/14-candidate-reranking.svg) · [差值监督](figures/25-paired-loss.svg)

[封面生成记录](cover.md) · [Lucide 图标许可](LICENSE-icons.txt)。牛肉饭来自 Food500 验证样例 69f807de，加菜示例对应训练记录 dish_1563996251 与 dish_1563996279。特征格与分支表达网络结构。双路汇合和特征序列排布参考 TokenFlow 图 3 和 VGGT 图 2。
