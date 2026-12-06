# FoodLens 当前项目状态

依据已有文件整理，截止2026-12-02（北京时间）；无新增训练、推理、指标重算或Stage5执行。

| 类别 | 项目状态与证据 |
|---|---|
| 已完成 | Food500冻结manifest/来源锁与现存数据审计；Nutrition固定2338/414/506标注；Caption A/B正式训练、逐epoch验证和4938 Test；Hybrid V2视觉迁移与506 Test；Existing Qwen LoRA三epoch及Original/LoRA P0配对506 Test。 |
| 已完成 | E1/E2/E3/E3b/E4行为诊断；Stage1 P0/P1四组4/48/414；Stage2五Prompt48筛选与P0/P1/P2完整414及剩余366；Stage3 A–D及配对Bootstrap/交互；Stage4 New LoRA L1三epoch、独立E/F、完整M0/L0/L1×P0/P2六组Validation和Bootstrap。 |
| 已完成 | GPU部署smoke、确定性CE和SCST backward修复回归、数据加载/并发性能验证。工程测试记录不作为正式模型效果。 |
| 部分完成 | SCST、Judge/人评核心实现存在；SCST有真实GPU小批反传，缺正式收敛/等步数CE对照；Judge/人评没有正式结果。Caption缓存有CPU验证，GPU收益未验证。课程最终Notebook/报告/幻灯片交付不能从已有技术方案推断已完成。 |
| 已完成工程准备但尚未运行 | Stage5入口、冻结Test manifest、16项不同CPU测试、已知诊断12张排除与494补充集、A/C历史预测复用核验；B/D/E/F正式2024条新预测尚未生成，六组Test统计尚未执行。 |
| 尚未开始 | 新六组Test确认、多训练种子、正式B-global结构消融、Judge/人评正式评价；E3c/E5/E6新增诊断未触发/未执行。没有独立证据的增强网格/超参搜索/额外预训练模型对照仅保留设计资料。 |
| 已尝试但失败或放弃 | 首次CUDA CE/SCST backward失败后修复；batch2不能保持Token/JSON一致而未用于正式推理；P1未改善Original；P4因Schema失败淘汰；New LoRA训练内预测无法复用为独立E，已独立生成E；Stage5首次大权重哈希内存137退出后改流式哈希，未进行模型推理。 |

技术路线从早期Legacy GRU Hybrid演进为Hybrid V2类别级Transformer，仅迁移Caption视觉骨干；Qwen采用HF Trainer/语言注意力QKV/O LoRA。完整决策见01_Project_Documents、09_Source_Code/FoodLens/foodlens_engineering中的既有说明与各实验REPORT。项目早期方案、Windows CPU记录、GPU smoke、正式结果、开发性Validation按原日期和条件同时保留。

注意：L0/L1均选checkpoint-441，但Trainer内Validation与独立推理上下文不同；Stage1使用P1，Stage3/4使用P2，不能只按A/B/C/D标签合并。Validation开发候选不等于独立Test确认。历史数据审计缺项见10_Archive_Manifest/MISSING_MATERIALS.md。
