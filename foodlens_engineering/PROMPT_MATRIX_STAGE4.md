# 第四阶段：P2训练及六组Validation矩阵

工程新增 `qwen-train --train-prompt-id` 和 `--validation-prompt-id`，默认均P0；推理原有 `--prompt-id` 独立保留。训练Collator两次会话构建使用相同文本，保持原assistant-only/EOS/padding监督。Prompt来源独立保存，不改变旧Adapter的QwenConfig/Processor加载协议；resume严格核对Prompt及原源码、环境、配置和数据。

本阶段正式决策：训练及Validation teacher-forced loss=P2-Completion，Validation generation=P0；从原模型全新注入LoRA，完全复用L0实际3epoch训练参数和选模条件。P0/P2原文与工程默认P0均不变。24项CPU/tiny Trainer/P0回归通过；全2338张Train、414张Validation监督序列和全部Validation/P0生成前缀审计通过，最长完整序列589Token，无超长或截断。

本地独立执行目录为 `artifacts/prompt-lora-stage4/run-20261201T173528Z/`。该目录不随Git分发，复现需要先取得固定课程数据/权重和历史基线，按目录内preflight、实际命令、输入配置及指纹核验。源码变化保存于engineering_changes.patch。完整无人值守守护流程依次训练、选模、核验E复用、新Adapter检查、全局最多3worker补E/F、统一评价、10k配对Bootstrap、报告、最终校验，然后按本轮用户明确授权sync并执行AutoDL官方shutdown。失败保存partial/failed状态和恢复说明后也关机；不释放或删除实例，不无限重试。

实际进度及最终是否完成以执行目录 `status.json` 为准；最终报告 `REPORT.md`，关机意图和检查 `shutdown.json`，全过程 `guardian.log`/`pipeline.log`。离线自检位于selftest，明确不是新模型实验结果。未使用Test、未重跑ABCD、未探索新Prompt。后续Test必须另行授权。
