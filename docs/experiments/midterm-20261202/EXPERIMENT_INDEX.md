# FoodLens 实验成果索引

归档日期：2026-12-02（北京时间）；共 75 个索引条目，包含正式实验条件、历史诊断、工程验证及明确标识的未运行计划。条目数不等于独立训练次数；各epoch、复用组及汇总分析分别标注。

指标仅转录已有结果；详细样本级数据与未列出的数值请查看每条证据目录和 `10_Archive_Manifest/EXISTING_METRICS.json`。不同历史Prompt、数据范围与Trainer/独立推理上下文不合并。

## EXP-001 正式 caption-a

- 任务 / 目的：任务一；完成课程主要模型训练及独立Test评价
- 条件 / 划分：caption-a；实际配置/run.json/epochs或Trainer记录；Food500 Test4938
- 状态：**已完成**
- 已有实测指标：samples=4938; BLEU-4=0.0400447; METEOR=0.104044; ROUGE-L=0.265459; CIDEr-D=0.244736
- 已有结论：保留全量Test四文本指标，A/B为两种已训练结构。
- 限制或异常：单seed42；Caption A从epoch12转4-worker，增强随机轨迹变化已记录。
- 证据：[03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-a/test_metrics.json](03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-a/test_metrics.json)；[03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-a](03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-a)

## EXP-002 正式 caption-b

- 任务 / 目的：任务一；完成课程主要模型训练及独立Test评价
- 条件 / 划分：caption-b；实际配置/run.json/epochs或Trainer记录；Food500 Test4938
- 状态：**已完成**
- 已有实测指标：samples=4938; BLEU-4=0.0464098; METEOR=0.112922; ROUGE-L=0.275357; CIDEr-D=0.323298
- 已有结论：保留全量Test四文本指标，A/B为两种已训练结构。
- 限制或异常：单次实际训练条件；完整指标以原文件为准。
- 证据：[03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-b/test_metrics.json](03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-b/test_metrics.json)；[03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-b](03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/caption-b)

## EXP-003 正式 hybrid-transfer

- 任务 / 目的：任务二；完成课程主要模型训练及独立Test评价
- 条件 / 划分：hybrid-transfer；实际配置/run.json/epochs或Trainer记录；Nutrition Test506
- 状态：**已完成**
- 已有实测指标：samples=506; name_micro_f1=0.390922; name_macro_f1=0.518182; json_valid_rate=1; schema_valid_rate=1; truncation_rate=0; BLEU-4=0.604259; METEOR=0.419122; ROUGE-L=0.761833; CIDEr-D=0.623627; total_weight_g_MAE=60.0911; total_calories_kcal_MAE=92.4443
- 已有结论：保留食材、重量、营养、合法率及文本指标；不与后续Validation混合排名。
- 限制或异常：单次实际训练条件；完整指标以原文件为准。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/hybrid-transfer/test_metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/hybrid-transfer/test_metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/hybrid-transfer](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/hybrid-transfer)

## EXP-004 正式 qwen-lora

- 任务 / 目的：任务二；完成课程主要模型训练及独立Test评价
- 条件 / 划分：qwen-lora；实际配置/run.json/epochs或Trainer记录；Nutrition Test506
- 状态：**已完成**
- 已有实测指标：samples=506; name_micro_f1=0.567784; name_macro_f1=0.661217; json_valid_rate=1; schema_valid_rate=1; truncation_rate=0; BLEU-4=0.649227; METEOR=0.445869; ROUGE-L=0.812349; CIDEr-D=1.02531; total_weight_g_MAE=49.2391; total_calories_kcal_MAE=88.6496
- 已有结论：保留食材、重量、营养、合法率及文本指标；不与后续Validation混合排名。
- 限制或异常：单次实际训练条件；完整指标以原文件为准。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/test_metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/test_metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora)

## EXP-005 正式 Qwen 配对 original

- 任务 / 目的：任务二；零样本与已有LoRA对照
- 条件 / 划分：original / P0 / greedy512；Test506
- 状态：**已完成**
- 已有实测指标：samples=506; name_micro_f1=0.11846; name_macro_f1=0.0688575; json_valid_rate=1; schema_valid_rate=1; truncation_rate=0; BLEU-4=0.240142; METEOR=0.238512; ROUGE-L=0.565638; CIDEr-D=0.0774735; total_weight_g_MAE=172.123; total_calories_kcal_MAE=221.285
- 已有结论：Original历史428/506为合法全零空记录；LoRA行为明显改善，具体任务指标保留原值。
- 限制或异常：此处为早期P0 Test，不是Stage5六组新Test。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/original_metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/original_metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/original.jsonl](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/original.jsonl)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/pair.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/pair.json)

## EXP-006 正式 Qwen 配对 finetuned

- 任务 / 目的：任务二；零样本与已有LoRA对照
- 条件 / 划分：finetuned / P0 / greedy512；Test506
- 状态：**已完成**
- 已有实测指标：samples=506; name_micro_f1=0.567784; name_macro_f1=0.661217; json_valid_rate=1; schema_valid_rate=1; truncation_rate=0; BLEU-4=0.649227; METEOR=0.445869; ROUGE-L=0.812349; CIDEr-D=1.02531; total_weight_g_MAE=49.2391; total_calories_kcal_MAE=88.6496
- 已有结论：Original历史428/506为合法全零空记录；LoRA行为明显改善，具体任务指标保留原值。
- 限制或异常：此处为早期P0 Test，不是Stage5六组新Test。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/finetuned_metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/finetuned_metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/finetuned.jsonl](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/finetuned.jsonl)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/pair.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-pair/pair.json)

## EXP-007 原始 Caption A 暂停与加载迁移

- 任务 / 目的：任务一；保留早期训练和恢复依据
- 条件 / 划分：原worker0训练12epoch后迁移worker4；Train17758 / Val1993
- 状态：**部分完成（历史阶段，后续正式训练已完成）**
- 已有实测指标：epoch12；暂停checkpoint已有SHA256见pause_status.json
- 已有结论：原始暂停与迁移记录保留；后续结果不覆盖早期Validation。
- 限制或异常：此目录本身无正式Test；权重排除。
- 证据：[]()；[06_Other_Experiments/experiments/required-20261125-loader4/loader-transition.json](06_Other_Experiments/experiments/required-20261125-loader4/loader-transition.json)

## EXP-008 Stage1 sanity4 A-original-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：A-original-P0；协议/全文Prompt随原目录保留；sanity4
- 状态：**已完成**
- 已有实测指标：samples=4; name_micro_f1=0; name_macro_f1=0; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=1; truncation_rate=0; total_weight_g_MAE=125.5; total_calories_kcal_MAE=73.775
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/A-original-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/A-original-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/A-original-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/A-original-P0)

## EXP-009 Stage1 sanity4 B-original-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：B-original-P1-Core-v1；协议/全文Prompt随原目录保留；sanity4
- 状态：**已完成**
- 已有实测指标：samples=4; name_micro_f1=0; name_macro_f1=0; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=1; truncation_rate=0; total_weight_g_MAE=125.5; total_calories_kcal_MAE=73.775
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/B-original-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/B-original-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/B-original-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/B-original-P1-Core-v1)

## EXP-010 Stage1 sanity4 C-lora-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：C-lora-P0；协议/全文Prompt随原目录保留；sanity4
- 状态：**已完成**
- 已有实测指标：samples=4; name_micro_f1=0.47619; name_macro_f1=0.5; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0; truncation_rate=0; total_weight_g_MAE=30; total_calories_kcal_MAE=46.875
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/C-lora-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/C-lora-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/C-lora-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/C-lora-P0)

## EXP-011 Stage1 sanity4 D-lora-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：D-lora-P1-Core-v1；协议/全文Prompt随原目录保留；sanity4
- 状态：**已完成**
- 已有实测指标：samples=4; name_micro_f1=0.555556; name_macro_f1=0.525; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0; truncation_rate=0; total_weight_g_MAE=20.5; total_calories_kcal_MAE=47.65
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/D-lora-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/D-lora-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/D-lora-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/sanity4/D-lora-P1-Core-v1)

## EXP-012 Stage1 validation48 A-original-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：A-original-P0；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.114286; name_macro_f1=0.1; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.791667; truncation_rate=0; total_weight_g_MAE=196.25; total_calories_kcal_MAE=230.34
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/A-original-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/A-original-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/A-original-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/A-original-P0)

## EXP-013 Stage1 validation48 B-original-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：B-original-P1-Core-v1；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.0208333; name_macro_f1=0.0208333; json_valid_rate=1; schema_valid_rate=0.979167; empty_record_rate=0.916667; truncation_rate=0; total_weight_g_MAE=212.583; total_calories_kcal_MAE=254.31
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/B-original-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/B-original-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/B-original-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/B-original-P1-Core-v1)

## EXP-014 Stage1 validation48 C-lora-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：C-lora-P0；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.536873; name_macro_f1=0.62468; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0; truncation_rate=0; total_weight_g_MAE=50.4167; total_calories_kcal_MAE=86.5833
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/C-lora-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/C-lora-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/C-lora-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/C-lora-P0)

## EXP-015 Stage1 validation48 D-lora-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：D-lora-P1-Core-v1；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.561934; name_macro_f1=0.640319; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0; truncation_rate=0; total_weight_g_MAE=57.0208; total_calories_kcal_MAE=90.8229
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/D-lora-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/D-lora-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/D-lora-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/run-20261201T140316Z/validation48/D-lora-P1-Core-v1)

## EXP-016 Stage1 full414 A-original-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：A-original-P0；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.113022; name_macro_f1=0.0859037; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.789855; truncation_rate=0; total_weight_g_MAE=208.432; total_calories_kcal_MAE=264.031
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/A-original-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/A-original-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/A-original-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/A-original-P0)

## EXP-017 Stage1 full414 B-original-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：B-original-P1-Core-v1；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.0375536; name_macro_f1=0.0317255; json_valid_rate=1; schema_valid_rate=0.995169; empty_record_rate=0.913043; truncation_rate=0; total_weight_g_MAE=233.833; total_calories_kcal_MAE=288.339
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/B-original-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/B-original-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/B-original-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/B-original-P1-Core-v1)

## EXP-018 Stage1 full414 C-lora-P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：C-lora-P0；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.503885; name_macro_f1=0.566468; json_valid_rate=0.992754; schema_valid_rate=0.992754; empty_record_rate=0; truncation_rate=0.00724638; total_weight_g_MAE=61.0193; total_calories_kcal_MAE=106.079
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/C-lora-P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/C-lora-P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/C-lora-P0](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/C-lora-P0)

## EXP-019 Stage1 full414 D-lora-P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：D-lora-P1-Core-v1；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.496681; name_macro_f1=0.556738; json_valid_rate=0.995169; schema_valid_rate=0.995169; empty_record_rate=0; truncation_rate=0.00483092; total_weight_g_MAE=66.1667; total_calories_kcal_MAE=110.104
- 已有结论：P1-Core-v1未改善Original；旧LoRA/P0仍保留适配收益。P1结果不可与后续P2混同。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/D-lora-P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/D-lora-P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/D-lora-P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/full414/D-lora-P1-Core-v1)

## EXP-020 Stage2 full414 P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P0；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.113022; name_macro_f1=0.0859037; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.789855; truncation_rate=0; total_weight_g_MAE=208.432; total_calories_kcal_MAE=264.031
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P0](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P0)

## EXP-021 Stage2 full414 P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P1-Core-v1；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.0375536; name_macro_f1=0.0317255; json_valid_rate=1; schema_valid_rate=0.995169; empty_record_rate=0.913043; truncation_rate=0; total_weight_g_MAE=233.833; total_calories_kcal_MAE=288.339
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P1-Core-v1)

## EXP-022 Stage2 full414 P2-Completion

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P2-Completion；协议/全文Prompt随原目录保留；full414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.239882; name_macro_f1=0.238046; json_valid_rate=0.997585; schema_valid_rate=0.968599; empty_record_rate=0.258454; truncation_rate=0.00241546; total_weight_g_MAE=107.684; total_calories_kcal_MAE=169.436
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P2-Completion/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P2-Completion/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P2-Completion](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/full414/P2-Completion)

## EXP-023 Stage2 remaining366 P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P0；协议/全文Prompt随原目录保留；remaining366
- 状态：**已完成**
- 已有实测指标：samples=366; name_micro_f1=0.112877; name_macro_f1=0.084055; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.789617; truncation_rate=0; total_weight_g_MAE=210.03; total_calories_kcal_MAE=268.45
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P0](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P0)

## EXP-024 Stage2 remaining366 P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P1-Core-v1；协议/全文Prompt随原目录保留；remaining366
- 状态：**已完成**
- 已有实测指标：samples=366; name_micro_f1=0.0394737; name_macro_f1=0.0331539; json_valid_rate=1; schema_valid_rate=0.997268; empty_record_rate=0.912568; truncation_rate=0; total_weight_g_MAE=236.62; total_calories_kcal_MAE=292.802
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P1-Core-v1)

## EXP-025 Stage2 remaining366 P2-Completion

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P2-Completion；协议/全文Prompt随原目录保留；remaining366
- 状态：**已完成**
- 已有实测指标：samples=366; name_micro_f1=0.237372; name_macro_f1=0.232675; json_valid_rate=0.997268; schema_valid_rate=0.969945; empty_record_rate=0.262295; truncation_rate=0.00273224; total_weight_g_MAE=110.833; total_calories_kcal_MAE=173.664
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P2-Completion/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P2-Completion/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P2-Completion](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/expansion/metrics/remaining366/P2-Completion)

## EXP-026 Stage2 validation48 P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P0；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.114286; name_macro_f1=0.1; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.791667; truncation_rate=0; total_weight_g_MAE=196.25; total_calories_kcal_MAE=230.34
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P0/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P0/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P0](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P0)

## EXP-027 Stage2 validation48 P1-Core-v1

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P1-Core-v1；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.0208333; name_macro_f1=0.0208333; json_valid_rate=1; schema_valid_rate=0.979167; empty_record_rate=0.916667; truncation_rate=0; total_weight_g_MAE=212.583; total_calories_kcal_MAE=254.31
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P1-Core-v1/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P1-Core-v1/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P1-Core-v1](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P1-Core-v1)

## EXP-028 Stage2 validation48 P2-Completion

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P2-Completion；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.261484; name_macro_f1=0.278999; json_valid_rate=1; schema_valid_rate=0.958333; empty_record_rate=0.229167; truncation_rate=0; total_weight_g_MAE=83.6667; total_calories_kcal_MAE=137.194
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P2-Completion/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P2-Completion/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P2-Completion](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P2-Completion)

## EXP-029 Stage2 validation48 P3-Granularity

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P3-Granularity；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.190083; name_macro_f1=0.169792; json_valid_rate=1; schema_valid_rate=0.979167; empty_record_rate=0.583333; truncation_rate=0; total_weight_g_MAE=149.688; total_calories_kcal_MAE=209.506
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P3-Granularity/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P3-Granularity/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P3-Granularity](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P3-Granularity)

## EXP-030 Stage2 validation48 P4-E3b

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：P4-E3b；协议/全文Prompt随原目录保留；validation48
- 状态：**已完成**
- 已有实测指标：samples=48; name_micro_f1=0.255738; name_macro_f1=0.301419; json_valid_rate=1; schema_valid_rate=0.645833; empty_record_rate=0; truncation_rate=0; total_weight_g_MAE=76.7708; total_calories_kcal_MAE=142.477
- 已有结论：P2/P3通过48张筛选；P4因17/48 Schema失败淘汰。P2按预定规则选中，扩展414/366均保留。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P4-E3b/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P4-E3b/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P4-E3b](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/validation48/P4-E3b)

## EXP-031 Stage3 matrix414 A

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：A；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.113022; name_macro_f1=0.0859037; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.789855; truncation_rate=0; total_weight_g_MAE=208.432; total_calories_kcal_MAE=264.031
- 已有结论：同P2下D−B Micro-F1 +25.86pp；D−C −0.54pp且CI跨0；Prompt与LoRA收益非简单相加。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/A/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/A/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/A](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/A)

## EXP-032 Stage3 matrix414 B

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：B；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.239882; name_macro_f1=0.238046; json_valid_rate=0.997585; schema_valid_rate=0.968599; empty_record_rate=0.258454; truncation_rate=0.00241546; total_weight_g_MAE=107.684; total_calories_kcal_MAE=169.436
- 已有结论：同P2下D−B Micro-F1 +25.86pp；D−C −0.54pp且CI跨0；Prompt与LoRA收益非简单相加。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/B/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/B/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/B](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/B)

## EXP-033 Stage3 matrix414 C

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：C；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.503885; name_macro_f1=0.566468; json_valid_rate=0.992754; schema_valid_rate=0.992754; empty_record_rate=0; truncation_rate=0.00724638; total_weight_g_MAE=61.0193; total_calories_kcal_MAE=106.079
- 已有结论：同P2下D−B Micro-F1 +25.86pp；D−C −0.54pp且CI跨0；Prompt与LoRA收益非简单相加。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/C/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/C/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/C](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/C)

## EXP-034 Stage3 matrix414 D

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：D；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.498495; name_macro_f1=0.557749; json_valid_rate=0.995169; schema_valid_rate=0.995169; empty_record_rate=0; truncation_rate=0.00483092; total_weight_g_MAE=65.2464; total_calories_kcal_MAE=109.837
- 已有结论：同P2下D−B Micro-F1 +25.86pp；D−C −0.54pp且CI跨0；Prompt与LoRA收益非简单相加。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/D/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/D/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/D](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/matrix414/D)

## EXP-035 Stage4 matrix414 M0/P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：M0/P0；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.113022; name_macro_f1=0.0859037; json_valid_rate=1; schema_valid_rate=1; empty_record_rate=0.789855; truncation_rate=0; total_weight_g_MAE=208.432; total_calories_kcal_MAE=264.031
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/A/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/A/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/A](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/A)

## EXP-036 Stage4 matrix414 M0/P2

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：M0/P2；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.239882; name_macro_f1=0.238046; json_valid_rate=0.997585; schema_valid_rate=0.968599; empty_record_rate=0.258454; truncation_rate=0.00241546; total_weight_g_MAE=107.684; total_calories_kcal_MAE=169.436
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/B/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/B/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/B](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/B)

## EXP-037 Stage4 matrix414 L0/P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：L0/P0；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.503885; name_macro_f1=0.566468; json_valid_rate=0.992754; schema_valid_rate=0.992754; empty_record_rate=0; truncation_rate=0.00724638; total_weight_g_MAE=61.0193; total_calories_kcal_MAE=106.079
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/C/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/C/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/C](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/C)

## EXP-038 Stage4 matrix414 L0/P2

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：L0/P2；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.498495; name_macro_f1=0.557749; json_valid_rate=0.995169; schema_valid_rate=0.995169; empty_record_rate=0; truncation_rate=0.00483092; total_weight_g_MAE=65.2464; total_calories_kcal_MAE=109.837
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/D/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/D/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/D](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/D)

## EXP-039 Stage4 matrix414 L1/P0

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：L1/P0；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.504933; name_macro_f1=0.56582; json_valid_rate=0.997585; schema_valid_rate=0.997585; empty_record_rate=0; truncation_rate=0.00241546; total_weight_g_MAE=62.3213; total_calories_kcal_MAE=100.944
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/E/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/E/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/E](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/E)

## EXP-040 Stage4 matrix414 L1/P2

- 任务 / 目的：补充实验：Prompt/LoRA；固定条件比较和诊断
- 条件 / 划分：L1/P2；协议/全文Prompt随原目录保留；matrix414
- 状态：**已完成**
- 已有实测指标：samples=414; name_micro_f1=0.508954; name_macro_f1=0.57491; json_valid_rate=0.992754; schema_valid_rate=0.992754; empty_record_rate=0; truncation_rate=0.00724638; total_weight_g_MAE=61.529; total_calories_kcal_MAE=104.755
- 已有结论：六组完整Validation；L1/P2 Micro-F1点估计最高50.90%，仅为开发性候选，未获独立Test确认。A–D复用，E/F独立推理。
- 限制或异常：Validation含Prompt开发样本；单seed；失败保留；不同阶段Prompt/上下文不同，不覆盖历史值。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/F/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/F/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/F](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/matrix414/F)

## EXP-041 L0 validation-147

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L0；训练Prompt P0；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.563666; METEOR=0.387567; ROUGE-L=0.763137; CIDEr-D=0.551635
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-147/metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-147/metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-147](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-147)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json)

## EXP-042 L0 validation-294

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L0；训练Prompt P0；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.617979; METEOR=0.4202; ROUGE-L=0.783207; CIDEr-D=0.61436
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-294/metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-294/metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-294](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-294)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json)

## EXP-043 L0 validation-441

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L0；训练Prompt P0；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.618495; METEOR=0.422857; ROUGE-L=0.784008; CIDEr-D=0.68886
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-441/metrics.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-441/metrics.json)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-441](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/validation-441)；[04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json](04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json)

## EXP-044 L1 validation-147

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L1；训练Prompt P2；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.568545; METEOR=0.390439; ROUGE-L=0.761391; CIDEr-D=0.563291
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-147/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-147/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-147](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-147)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json)

## EXP-045 L1 validation-294

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L1；训练Prompt P2；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.607391; METEOR=0.414619; ROUGE-L=0.779109; CIDEr-D=0.648931
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-294/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-294/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-294](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-294)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json)

## EXP-046 L1 validation-441

- 任务 / 目的：任务二 / LoRA训练；逐epoch验证与checkpoint选择
- 条件 / 划分：L1；训练Prompt P2；生成P0；Train2338 / Val414
- 状态：**已完成**
- 已有实测指标：BLEU-4=0.629312; METEOR=0.429785; ROUGE-L=0.785477; CIDEr-D=0.657732
- 已有结论：三epoch最终选checkpoint-441；训练内BF16 forward上下文与独立推理不同。
- 限制或异常：不可把Trainer内Validation直接当作独立C/E预测；不同训练Prompt loss不用于直接排名。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-441/metrics.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-441/metrics.json)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-441](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/validation-441)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/l1/trainer/best.json)

## EXP-047 Original Qwen E1

- 任务 / 目的：补充实验：异常诊断；定位空JSON/全零行为
- 条件 / 划分：E1固定样本/Prompt；完整输入张量与Token留存；Test中有意选择12例；E4为6次换图
- 状态：**已完成**
- 已有实测指标：12例，9空/3非空；12/12复现历史raw/Token
- 已有结论：复现合法空JSON行为
- 限制或异常：目的性诊断集合不可外推；E2为文本任务，Schema不适用。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E1](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E1)；[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-048 Original Qwen E2

- 任务 / 目的：补充实验：异常诊断；定位空JSON/全零行为
- 条件 / 划分：E2固定样本/Prompt；完整输入张量与Token留存；Test中有意选择12例；E4为6次换图
- 状态：**已完成**
- 已有实测指标：12/12非空自然语言描述
- 已有结论：存在基础视觉响应，仍有误识别
- 限制或异常：目的性诊断集合不可外推；E2为文本任务，Schema不适用。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E2](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E2)；[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-049 Original Qwen E3

- 任务 / 目的：补充实验：异常诊断；定位空JSON/全零行为
- 条件 / 划分：E3固定样本/Prompt；完整输入张量与Token留存；Test中有意选择12例；E4为6次换图
- 状态：**已完成**
- 已有实测指标：12/12相同空记录
- 已有结论：普通结构化说明不足
- 限制或异常：目的性诊断集合不可外推；E2为文本任务，Schema不适用。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E3](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E3)；[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-050 Original Qwen E3b

- 任务 / 目的：补充实验：异常诊断；定位空JSON/全零行为
- 条件 / 划分：E3b固定样本/Prompt；完整输入张量与Token留存；Test中有意选择12例；E4为6次换图
- 状态：**已完成**
- 已有实测指标：12/12合法非空；macro F1 0.5278；重量MAE25.92g、热量MAE44.80kcal
- 已有结论：加强指令可解除空记录退化，但不证明可靠营养预测
- 限制或异常：目的性诊断集合不可外推；E2为文本任务，Schema不适用。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E3b](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E3b)；[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-051 Original Qwen E4

- 任务 / 目的：补充实验：异常诊断；定位空JSON/全零行为
- 条件 / 划分：E4固定样本/Prompt；完整输入张量与Token留存；Test中有意选择12例；E4为6次换图
- 状态：**已完成**
- 已有实测指标：6/6跟随替换图片；输入及输出Token核验一致
- 已有结论：受测条件下有视觉依赖证据
- 限制或异常：目的性诊断集合不可外推；E2为文本任务，Schema不适用。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E4](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/evidence/E4)；[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-052 E3c/E5/E6 条件分支

- 任务 / 目的：补充实验：异常诊断；可选进一步诊断
- 条件 / 划分：简化Schema/采样/LoRA新对照；计划诊断集合
- 状态：**尚未开始（未触发/未执行）**
- 已有实测指标：无新结果
- 已有结论：已有E3b/E4证据满足停止条件；E6只复用历史LoRA参照。
- 限制或异常：不得将66行汇总误当本轮66次生成；本轮只新增18次。
- 证据：[05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md](05_Prompt_LoRA_Experiments/external_reports/final_qwen_diagnosis_2026-11-29/final_conclusion.md)

## EXP-053 Food500 冻结与审计

- 任务 / 目的：数据集；保留已有整体结论及原始依据
- 条件 / 划分：官方Caption+HF图片映射；原报告指定划分
- 状态：**已完成**
- 已有实测指标：24689 captions；17758/1993/4938；24675 unique images
- 已有结论：固定manifest及跨划分去重；5条缺图与126条冲突Train排除。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。 六份早期构建原始证据未找到，现有冻结哈希不等于原文件。
- 证据：[02_Datasets/FoodLens/data/caption_data_lock.json](02_Datasets/FoodLens/data/caption_data_lock.json)；[02_Datasets/FoodLens/data/sources.json](02_Datasets/FoodLens/data/sources.json)；[02_Datasets/artifacts/autodl-audit](02_Datasets/artifacts/autodl-audit)

## EXP-054 Nutrition5k 课程数据审计

- 任务 / 目的：数据集；保留已有整体结论及原始依据
- 条件 / 划分：教学云平台固定划分；原报告指定划分
- 状态：**已完成**
- 已有实测指标：2338/414/506，共3258 RGB
- 已有结论：原划分保留；完整标注、来源哈希及审计均归档。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[02_Datasets/FoodLens/data/README.md](02_Datasets/FoodLens/data/README.md)；[02_Datasets/FoodLens/data/annotations](02_Datasets/FoodLens/data/annotations)；[02_Datasets/FoodLens/data/sources.json](02_Datasets/FoodLens/data/sources.json)；[02_Datasets/artifacts/autodl-audit](02_Datasets/artifacts/autodl-audit)

## EXP-055 四文本指标资源验证

- 任务 / 目的：其他工程实验；保留已有整体结论及原始依据
- 条件 / 划分：identity control；Java METEOR；foodlens.word_v1；原报告指定划分
- 状态：**已完成**
- 已有实测指标：BLEU≈1 / METEOR1 / ROUGE-L1 / CIDEr-D10
- 已有结论：验证指标链路；CIDEr-D使用原x10单位。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/resources/metrics-control.json](06_Other_Experiments/experiments/deploy-20261125-1215/resources/metrics-control.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-056 加载优化与并发性能

- 任务 / 目的：其他工程实验；保留已有整体结论及原始依据
- 条件 / 划分：workers0/4；CPU input和真实训练短测；原报告指定划分
- 状态：**已完成**
- 已有实测指标：input 99.62→280.25 samples/s；真实训练短测3.05x；A/B并发1.89x
- 已有结论：输入/短测/共享GPU结果分别解释，不等于独占完整训练加速。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[]()；[01_Project_Documents/FoodLens/outputs/required-20261125-loader4.md](01_Project_Documents/FoodLens/outputs/required-20261125-loader4.md)

## EXP-057 Prompt 推理性能探索

- 任务 / 目的：其他工程实验；保留已有整体结论及原始依据
- 条件 / 划分：concurrency1/2/3；batch2；原报告指定划分
- 状态：**已完成**
- 已有实测指标：固定六次并发输出一致；batch2有效Token/JSON不一致
- 已有结论：正式保持逐图片API，选并发3。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/REPORT.md](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/REPORT.md)

## EXP-058 Stage1 配对Bootstrap与交互

- 任务 / 目的：补充实验：Prompt/LoRA；保留已有整体结论及原始依据
- 条件 / 划分：P0/P1 × Original/Existing LoRA；原报告指定划分
- 状态：**已完成**
- 已有实测指标：10000次图片级配对；完整区间见bootstrap
- 已有结论：P1未解决Original空记录；失败候选保留。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1](05_Prompt_LoRA_Experiments/artifacts/prompt-validation-20261201-stage1)

## EXP-059 Stage2 Prompt筛选与414扩展

- 任务 / 目的：补充实验：Prompt/LoRA；保留已有整体结论及原始依据
- 条件 / 划分：P0/P1/P2/P3/P4；48筛选、414完整、366补充；原报告指定划分
- 状态：**已完成**
- 已有实测指标：P4 17/48 Schema失败；P2胜出，详见比较与配对统计
- 已有结论：P2改善任务完成但有Precision/碳水代价；366仍是Validation。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/REPORT.md](05_Prompt_LoRA_Experiments/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/REPORT.md)

## EXP-060 Stage3 A/B/C/D 配对与交互

- 任务 / 目的：补充实验：Prompt/LoRA；保留已有整体结论及原始依据
- 条件 / 划分：M0/L0 × P0/P2；原报告指定划分
- 状态：**已完成**
- 已有实测指标：D−B Micro +25.86pp [22.93,28.79]；交互−13.23pp
- 已有结论：有效Prompt未消除LoRA收益；LoRA上Prompt改善不稳定。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/INTERPRETATION.md](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z/INTERPRETATION.md)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage3/run-20261201T170209Z)

## EXP-061 Stage4 L0/L1训练条件和选模

- 任务 / 目的：补充实验：Prompt/LoRA；保留已有整体结论及原始依据
- 条件 / 划分：P0训练/P2训练；同seed42、3epoch、441step；原报告指定划分
- 状态：**已完成**
- 已有实测指标：L1 epoch3 P0 Validation Micro0.5089103；选441
- 已有结论：监督边界与长度审计通过；E不能复用Trainer输出，实际独立推理。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/REPORT.md](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/REPORT.md)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/epoch_comparison.csv](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/epoch_comparison.csv)

## EXP-062 Stage4 六组Bootstrap与交互

- 任务 / 目的：补充实验：Prompt/LoRA；保留已有整体结论及原始依据
- 条件 / 划分：M0/L0/L1 × P0/P2，各414张；原报告指定划分
- 状态：**已完成**
- 已有实测指标：10000次配对Bootstrap；L1/P2 Micro0.5089544
- 已有结论：L1/P2为开发候选；完整区间与不利指标保留，不宣称独立Test成立。
- 限制或异常：按原报告适用范围解释；历史版本独立保留。
- 证据：[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/REPORT.md](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/REPORT.md)；[05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/bootstrap](05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z/bootstrap)

## EXP-063 部署 smoke a

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：a；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a/evaluation.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a/evaluation.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/a)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-064 部署 smoke b

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：b；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b/evaluation.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b/evaluation.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-065 部署 smoke b-global

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：b-global；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global/evaluation.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global/evaluation.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/b-global)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-066 部署 smoke hybrid

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：hybrid；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid/evaluation.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid/evaluation.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/hybrid)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-067 部署 smoke scst

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：scst；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst/evaluation.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst/evaluation.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/scst)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-068 部署 smoke qwen-original

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：qwen-original；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：2张Val；合法JSON、均54Token；不代表营养正确
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-original/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-original/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-original](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-original)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-069 部署 smoke qwen-lora

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：qwen-lora；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-070 部署 smoke qwen-lora-short-initial

- 任务 / 目的：任务一 / 任务二 / 选做原型；验证真实GPU训练、恢复、生成和评价
- 条件 / 划分：qwen-lora-short-initial；BF16；tiny子集/原报告配置；Train摘录 / Val摘录
- 状态：**已完成（工程smoke）**
- 已有实测指标：真实GPU小批链路；A/B/B-global/Hybrid/SCST各4次更新；Qwen LoRA 2次更新
- 已有结论：链路通过；SCST真实奖励反传、B-global仅smoke，不能称正式收敛结果。
- 限制或异常：极少更新/极小数据；qwen-lora-short-initial为早期探索版本。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora-short-initial/result.json](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora-short-initial/result.json)；[06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora-short-initial](06_Other_Experiments/experiments/deploy-20261125-1215/smoke/qwen-lora-short-initial)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-071 CUDA首次失败及修复验证

- 任务 / 目的：其他工程实验；保留失败机制与回归依据
- 条件 / 划分：确定性CE、cuDNN GRU/SCST backward；真实GPU小批及回归测试
- 状态：**已尝试失败，后修复通过**
- 已有实测指标：新增CUDA3项；其余通过项见部署报告
- 已有结论：展平CE与eval下可反传GRU策略修复；失败日志保留。
- 限制或异常：不等于所有库/所有硬件均已验证。
- 证据：[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)；[06_Other_Experiments/experiments/deploy-20261125-1215/logs](06_Other_Experiments/experiments/deploy-20261125-1215/logs)

## EXP-072 Caption生成缓存与Legacy Hybrid路线

- 任务 / 目的：其他工程实验；保留早期架构、Dropout/缓存、迁移决策
- 条件 / 划分：GRU/KV缓存默认关闭；Legacy GRU与当前Hybrid V2分开；CPU合成测试/已有延时记录
- 状态：**部分完成（历史验证）**
- 已有实测指标：原始延时及CPU测试见CAPTION_CACHE_FIXES.md
- 已有结论：缓存不改变CE teacher forcing；Legacy Hybrid已被V2主线替代。
- 限制或异常：GPU缓存显存收益未测；空历史目录不能视作丢失正式实验。
- 证据：[09_Source_Code/FoodLens/foodlens_engineering/CAPTION_CACHE_FIXES.md](09_Source_Code/FoodLens/foodlens_engineering/CAPTION_CACHE_FIXES.md)；[09_Source_Code/FoodLens/foodlens_engineering/HYBRID_V2.md](09_Source_Code/FoodLens/foodlens_engineering/HYBRID_V2.md)；[09_Source_Code/FoodLens/foodlens_engineering/IMPLEMENTATION_STATUS.md](09_Source_Code/FoodLens/foodlens_engineering/IMPLEMENTATION_STATUS.md)

## EXP-073 Stage5六组Test工程准备

- 任务 / 目的：任务二 / 补充实验；冻结Test矩阵及历史复用核验
- 条件 / 划分：A/C复用；B/D/E/F待生成2024条；Test506；排除已知诊断12张后补充494
- 状态：**已完成工程准备但尚未运行**
- 已有实测指标：16项不同CPU测试通过；无新六组Test指标
- 已有结论：prepared/reuse_audit及manifest已备妥，正式Test未启动。
- 限制或异常：第一次只读准备内存137退出记录保留；补充494不保证绝对未接触。
- 证据：[09_Source_Code/FoodLens/foodlens_engineering/STAGE5_TEST_PREPARATION.md](09_Source_Code/FoodLens/foodlens_engineering/STAGE5_TEST_PREPARATION.md)；[05_Prompt_LoRA_Experiments/artifacts/stage5-test/preparation_status.json](05_Prompt_LoRA_Experiments/artifacts/stage5-test/preparation_status.json)；[05_Prompt_LoRA_Experiments/artifacts/stage5-test/prepared](05_Prompt_LoRA_Experiments/artifacts/stage5-test/prepared)

## EXP-074 SCST正式对照 / Judge / 人评

- 任务 / 目的：选做任务；课程选做方案及后续实验
- 条件 / 划分：SCST代码+GPU smoke；Judge/人评工具；等步数CE控制；计划Train/Val/Test
- 状态：**部分完成（实现/SCST smoke）；正式对照及Judge尚未开始**
- 已有实测指标：无正式SCST收敛、Judge或人评结果
- 已有结论：核心代码存在，不能从方案文字推断正式评价已完成。
- 限制或异常：未做付费Judge/多seed确认；不生成虚构结果。
- 证据：[09_Source_Code/FoodLens/foodlens_engineering/IMPLEMENTATION_STATUS.md](09_Source_Code/FoodLens/foodlens_engineering/IMPLEMENTATION_STATUS.md)；[09_Source_Code/FoodLens/foodlens_engineering/README.md](09_Source_Code/FoodLens/foodlens_engineering/README.md)；[06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md](06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md)

## EXP-075 历史方案、预训练对照/增强/超参规划

- 任务 / 目的：其他历史研究；保留设计演变及未运行边界
- 条件 / 划分：proposal/research/notebooks/第五章；以正式run.json为实际条件；设计/参考资料
- 状态：**尚未开始或仅设计（无独立实测证据）**
- 已有实测指标：未找到独立完整超参网格、增强消融、多seed或额外预训练模型正式结果
- 已有结论：文档与代码仅作为历史设计依据。
- 限制或异常：不将参考Notebook/计划当作已执行实验。
- 证据：[01_Project_Documents/FoodLens/docs](01_Project_Documents/FoodLens/docs)；[09_Source_Code/FoodLens/notebooks](09_Source_Code/FoodLens/notebooks)
