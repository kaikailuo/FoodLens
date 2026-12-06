# 中期实验依据（截至 2026-12-02）

本目录提取既有归档的汇总证据，2026-12-06 整理入库；本次没有训练、推理或重算指标。

- [项目状态](PROJECT_STATUS.md)、[原实验索引](EXPERIMENT_INDEX.md)：保留原归档的描述；其中原路径是外部归档内路径，不是本仓库文件承诺。
- [来源映射与 SHA-256](source_manifest.json)：小型指标、六组比较、Bootstrap 和训练曲线记录位于 `evidence/`，指标移除逐样本数组，保留汇总值；来源和提交文件的哈希分别记录。
- `audit/`：既有实验复核摘要（机器路径改为相对来源标识）；METEOR 没有在该次本地审计中独立重算。
- 研究解释与限制见 [中期分析](../../midterm/02_EXPERIMENT_RESULTS_AND_FINDINGS.md)及[证据缺口](../../midterm/05_EVIDENCE_AND_OPEN_ISSUES.md)。

原完整归档名为 `FoodLens_Midterm_Archive_20261202/FoodLens_Midterm_Archive`，仅保留本地 `reports/`；需要完整数据、运行配置、逐样本预测或源码快照时向实验维护成员领取同名归档，以来源映射校验。本仓库未提供下载地址，也不把该归档作为日常报告编译输入。归档运行代码与当前 main 不保证相同；复现实验需使用原记录的代码、环境与数据版本。

已有 Caption A/B、Hybrid V2、Qwen 历史 Test 和六组开发 Validation 记录；六组正式 Test 尚缺 B/D/E/F 共 2024 条新预测。正式 SCST 对照、Judge/人评、多种子与有效迁移收益仍无完整证据。不得把开发 Validation 或 GPU smoke 当作这些实验已完成。
