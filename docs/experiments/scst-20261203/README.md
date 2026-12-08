# SCST 首轮三组对照依据

实验于 2026-12-03 完成，2026-12-05 通过 SSH 核验。本目录为中期报告的精简证据，不包含图片、逐图完整预测或模型张量。它记录当前配置的负结果，不表示 SCST 已正式收敛或取得收益。

- [summary.json](summary.json)：四指标、失败/截断、数据及权重哈希、环境、训练日志汇总、固定 DF 的配对 Bootstrap。
- [comparison.csv](comparison.csv)：4938 条 Test 的三组汇总。
- [ce-continue-epochs.jsonl](ce-continue-epochs.jsonl)、[scst-epochs.jsonl](scst-epochs.jsonl)：每100步的完整验证轨迹。
- [CE 配置](ce-continue-config.json)、[SCST 配置](scst-config.json)：两组实际配置。

完整产物保留在原实验服务器的 FoodLens 工程 `artifacts/scst-formal-20261203T001457/`，由实验负责人按该目录名交接；该运行目录是定位信息，不是长期公共下载地址。正式交付仍需另行提供持久领取位置。原始 CE 权重在其中的 `ce-original/best.pt`，各分支保存 `best.pt`、`last.pt`、`train.jsonl`、预测及指标，冻结源码位于 `source/`，实际命令位于 `commands.json`。领取后按 summary 中的 SHA-256 核对，不依赖个人绝对路径。

两组均从相同 CE 权重初始化，各训练1000步，按 Val CIDEr-D 选择新增阶段的最佳权重（继续 CE 第200步，SCST 第700步）。配置中的10个 epoch 实际每周期限100步，不是完整10遍。原始历史Val最优0.243791来自旧训练记录，未在本次统一实现下补测第0步。Test推理和评价则统一协议；全部4938条进入分母，缺失/失败为0。

SCST的CIDEr-D相对原始CE下降约1.65%，相对继续CE下降约0.20%；固定测试DF的图片级配对区间均跨0。summary 的 Bootstrap 是5000次、seed20261205，不包含训练种子差异或重采样DF。尚未确认过拟合、优化器重置或混合梯度比例是下降原因；相应消融、固定训练探针与融合系数研究属于后续计划。

本次核验重算了manifest、奖励DF、权重及预测哈希，核对冻结源码、划分ID/重复组隔离及Train-only奖励ID；未重跑训练、完整四指标或图片全集审计。图像检查状态沿用运行时保存的审计。精简数据由既有冻结产物提取，不能代替完整复现输入。
