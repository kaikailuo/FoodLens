# FoodLens 实验索引

报告中的数值可按下表回查。选型只读验证集，测试阶段用锁定配置复测。训练环境、历史命令与数据指纹保存在各阶段记录中。

| 阶段 | 研究问题与证据 |
| --- | --- |
| [12 月 28 日补充实验](20261228/README.md) | 描述生成十节点、解码消融、盲评与差值监督、任务二 170 项验证配置和 S3 冻结复测。含离线核验与实验工作簿 |
| [12 月 25 日组员交接与两轮复核](4090d-20261225/README.md) | 4090D 真实与随机配对、迁移、SCST、评审、营养验证及 4,938 图冻结重排复测。含两轮汇总、四张图与核对入口 |
| [中期基线](midterm-20261202/README.md) | 对比 A、B、B-global、Hybrid V2 与 Qwen 微调，保留早期正式训练和测试记录 |
| [单采样 SCST](scst-20261203/README.md) | 研究整句奖励相对等步数交叉熵续训的影响 |
| [奖励筛选](../../foodlens_engineering/scripts/scst_reward_screen/README.md) | 512 条开发样本上的四组试验，供后续实验设计参考 |
| [视觉迁移与配对训练](../../foodlens_engineering/IMPROVEMENTS.md) · [RGB 验证](../../foodlens_engineering/RGB_VALIDATION.md) | 从视觉特征、预测菜名到营养预测分支，建立上一版[冻结测试方案](../../foodlens_engineering/FROZEN_TEST.md) |
| [多采样 SCST 与 RLOO](multisample-20261223/README.md) | 固定单一训练种子，比较采样数与奖励基线。独立的验证集补充实验 |
| [最终选型](validation-20261223/README.md) | `0b9cbd9`，覆盖菜名、SCST、候选重排、差值监督与盲评 |
| [冻结复测](loop-test-20261223/README.md) | `08e5a68` 执行推理，`3c4ffd5` 汇总上一版和本轮结果。两次使用同一测试集 |
| [归档验证预测的增量分析](../report/final/evidence/increments/README.md) | 利用 239 对验证图复算热量等五项增量误差，按共享图片的连续链估计区间 |

## 从结果回到代码

- [验证入口](../../foodlens_engineering/scripts/run_validation_loops.sh)使用新的输出和临时目录。依赖原始基线、视觉模型和 RGB 缓存，环境变量见[验证记录](validation-20261223/README.md#复现与交接)。
- [差值监督](../../foodlens_engineering/scripts/loop_quantity.py)负责配对、训练与单图估计。[推理融合](../../foodlens_engineering/scripts/loop_integrate.py)将总量预测与食材分支组合。图 13 的计算关系和配置哈希见[方法复核](../report/final/evidence/method.md)。
- [正式复测入口](../../foodlens_engineering/scripts/run_loop_test.sh)先冻结输入，预测封存后才计分。数据盘归档名称与上游依赖见[复测交接](loop-test-20261223/README.md#复现与交接)。模型、逐图原始预测和历史缓存均另存。
- [结题报告](../report/final/FoodLens.md)和[答辩讲稿](../report/final/slides/Talk.md)使用同一批正式汇总。没有课程数据时可按[复算说明](../report/final/README.md#复核实验)核对表格与验证集增量。
