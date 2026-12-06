# FoodLens 实验结果与研究发现

截止 2026-12-02（北京时间）。本轮只读取既有实验、连接样本 ID、复核计数与算术；没有训练、模型推理或修改评价协议。所有表保留原始评价总体，未因解析失败、截断或效果不佳删样本。表中小数按展示精度舍入，原文件保留完整精度。

## 1. 证据路径与阅读约定

下列缩写均从仓库根展开；后文 `C/caption-a/test_metrics.json` 等是明确的相对文件定位。花括号表示分别读取列出的文件，不是实际文件名。

| 缩写 | 仓库相对目录 |
|---|---|
| A | `reports/FoodLens_Midterm_Archive_20261202/FoodLens_Midterm_Archive` |
| D | `A/02_Datasets/FoodLens/data` |
| C | `A/03_Task1_Image_Captioning/artifacts/required-20261125-accelerated` |
| N | `A/04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated` |
| P | `A/05_Prompt_LoRA_Experiments` |
| E | `P/external_reports/final_qwen_diagnosis_2026-11-29` |
| S1 | `P/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z` |
| S2 | `P/artifacts/prompt-diagnostics-round2/run-20261201T162853Z` |
| S3 | `P/artifacts/prompt-lora-stage3/run-20261201T170209Z` |
| S4 | `P/artifacts/prompt-lora-stage4/run-20261201T173528Z` |
| S5 | `P/artifacts/stage5-test` |
| K | `A/09_Source_Code/FoodLens/foodlens_engineering` |

可点击入口：[实验索引](../experiments/midterm-20261202/README.md)、[当前状态](../experiments/midterm-20261202/README.md)、[六组比较 CSV](../experiments/midterm-20261202/README.md)。

“证据充分”限定为保存的模型、数据、协议与运行条件；“初步支持”指趋势有依据但重复性或外推不足；“未获支持”指当前不能证明所述假设，不代表已证明其反面；“尚未验证”指没有对应正式实验。

## 2. 首先固定评价口径

| 对象 | 实际定义／分母 | 来源及解释边界 |
|---|---|---|
| Caption 文本 | 单参考，`foodlens.word_v1`：NFKC、小写、词／标点切分；BLEU-4 为语料分数 | `C/*/test_metrics.json.protocol`；不能把逐图 BLEU 平均当语料 BLEU |
| 文本单位 | BLEU-4/METEOR/ROUGE-L 原始 0–1；CIDEr-D scorer 原始 x10，未额外 x100 | 同上；CIDEr 0.323298 不写成未标单位的 32.33 |
| 指标后端 | pycocoevalcap 1.2；Java METEOR；CIDEr-D 固定 `ruotianluo/cider@dbb3960…`、sigma=6 | `K/foodlens/caption_metrics.py`、原 metrics 的 protocol；identity control 的 CIDEr=10 是后端检查，不是模型效果 |
| CIDEr DF | 实际离线评价使用当前评价 reference 语料；SCST reward 另用训练集固定 DF | `K/foodlens/caption_metrics.py:score_captions/build_df_cache/CiderDReward`；与第五章部分文字不同，跨划分 CIDEr 不直接比；离线使用参考不等于训练看到 Test |
| 任务二文本 | 规范化完整 JSON：名称合并排序、固定字段、一位小数、紧凑格式；无效输出记空候选 | `N/*/test_metrics.json.text.protocol`、`K/foodlens/caption_metrics.py:score_record_texts`；字段与格式会贡献重合，不能与 Caption 跨任务排名 |
| 名称 F1 | 规范化完整名称精确匹配；Micro 从全语料 TP/FP/FN 求值；`name_macro_f1` 为每图 F1 平均 | `K/foodlens/metrics.py:evaluate_records`；不是按食材类别平均的 Macro；同义改写、复合名称可能造成不匹配 |
| 名称遗漏／不匹配 | FN/(TP+FN)、FP/(TP+FP) | `S4/comparison414.csv`；后者原字段名含 hallucination，但只是不匹配代理，不是人工视觉幻觉率 |
| 食材重量 | Matched：命中交集；Union：两侧名称并集、缺失侧置零，另保留非法项误差 | `weight_matched/weight_union/matched_truth_coverage`；分母是食材事件，各模型不同；Matched 必须配覆盖率 |
| 整餐数值 | 五字段各自全样本 MAE/MSE；g/g² 或 kcal/kcal² | `totals.<field>.{mae,mse,count}`；不混合不同单位平均；MSE 包括失败处理，非仅成功样本的条件精度 |
| 失败处理 | 不可解析／缺失：空食材、整餐零向量；Schema 失败：保留可读有限非负字段，其他置零 | `metrics.json.protocol.failure_*`；与文本指标的“无效全记空”不同，不可一概说所有错误全部清零 |
| 结构与空内容 | JSON 合法、Schema 合法、合法空／合法非空／无效分别报告 | `S4/comparison414.csv`；合法空允许通过 Schema；全样本是比例分母 |

历史 Test 的四文本均有保存值。本地 `reports/experiment_audit_2026-11-29/full_metrics.md`、`metric_differences.json` 复核了结构／数值和三项文本；当次 Java 不在 PATH，METEOR **没有独立重算**。本轮也未声称重新跑过 Java 指标。

## 3. 数据与分布：哪些问题影响结论

| 数据／审计项 | 实际结果 | 来源与强度 |
|---|---|---|
| Food500 冻结 Caption 行／唯一图 | 24,689 / 24,675；Train 17,758/17,747，Val 1,993/1,990，Test 4,938/4,938 | `D/caption_manifest.jsonl` 的 split/image/sha256，本轮重计；`D/caption_data_lock.json` |
| Food500 清洗闭合 | 官方本地 24,820 条 = 冻结 24,689 + 跨 Train/Test 排除 126 + 无图 5 | `docs/reviews/FOOD500_MANIFEST_FINAL_20261124.md` §3–5；报告级证据，部分原始构建附件缺失 |
| Nutrition 固定划分 | Train 2,338；Val 414；Test 506 | `D/annotations/{train,val,test}.jsonl`、`D/sources.json`；行数与哈希本轮核对 |
| 训练食材类别 | 151 真实规范化全名 + 4 特殊符号 = 155 类别词表项 | `N/hybrid-transfer/run.json.ingredient_vocabulary.tokens`；155 不是实际食材种数 |
| 未见名称 | Val 5 类涉及 32 图；Test 3 类涉及 9 图 | `D/annotations/*.jsonl` 的训练全名集合差，本轮重计；V2 不扩表，原真值仍计 FN |
| 单食材比例 | Train 770/2338=32.93%；Val 78/414=18.84%；Test 175/506=34.58% | 同上 `target.items`；Val 更复杂，Val/Test 分数变化不能解释为模型进步或退步 |
| 整餐重量中位数 | Train/Val/Test：172/215/161 g | 同上 `target.total_weight_g`；仅描述分布，不是误差结果 |
| 食材和与总重不一致 | 差绝对值 >0.1g：Train/Val/Test 为 1214/296/260 图 | 同上；不是 Schema 错，不应强制改标签或把两头预测设为严格相等 |
| 疑似跨划分关系 | 历史 dHash≤4 共 536 候选对、348 ID；138 相同 target 组中 60 跨划分 | `docs/reviews/DATA_MANIFEST_ACCEPTANCE_20261124.md` §3；候选并非已裁定泄漏，原附件和人工裁定不足 |

对研究可信度最关键的是图文映射、跨划分重复、闭集未见类、份量／食材复杂度分布与全样本失败处理。路径重命名、JSONL 格式和 worker 数只是实现／性能问题，除非它们改变输入或随机轨迹。完整数据研究背景与来源版本见 01；材料缺口见 05。

## 4. 任务一：两种自主描述结构

### 4.1 研究问题与实验矩阵

研究问题：全局视觉条件的循环生成，与保留空间位置并使用自／交叉注意力的生成路线，在同一食物描述任务上有何总体差异？

| 条件 | 实际结构与意图 | 真实完成范围 | 可比较内容 |
|---|---|---|---|
| A | 冻结 ImageNet ResNet18 → GAP512 → tanh 投影256；词嵌入256与视觉条件256每步拼接；单层 GRU256，初始状态也用视觉条件 | 正式 CE，Val 选模，Test4938 | 轻量全局条件描述基线 |
| B | 同 CNN 网格49×512 → 投影256+二维位置 → 2层视觉 Encoder；2层因果文本 Decoder+cross attention，4头、FFN1024 | 正式 CE，Val 选模，Test4938 | 网格 Transformer 整体路线 |
| B-global | GAP 单视觉 token 输入 B 的 Transformer 路线 | 实现与 GPU smoke 4 更新；无正式收敛／Test | 空间信息消融尚未完成 |
| A+SCST／等步 CE | 同一正式 A 初始化，比较奖励优化与额外 CE | SCST 核心与 GPU smoke；正式三方对照未运行 | 尚不能报告优化增益 |

架构来源：`K/foodlens/models.py:VisualEncoder/CaptionA/CaptionB`、`C/*/run.json.train_config.model`；smoke 来源 `A/06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md` §5。A/B 同时改变视觉表示、位置编码、编码器和解码器，不是纯注意力消融。

### 4.2 实际训练和选模

两组均使用 seed42、CUDA BF16、batch16/accumulation1、AdamW lr3e-4、weight decay0.01；StepLR 每5轮×0.5，最多30轮，patience5、tolerance1e-6。词表4210含特殊符号，仅由训练集拟合；CE teacher forcing，greedy64 token，生成缓存关闭；Resize256/CenterCrop224，训练水平翻转、ImageNet 归一化。来源：`C/{caption-a,caption-b}/run.json.{train_config,vocab,length_audit}`、`K/foodlens/data.py`。

A 实际停止29轮，最佳 epoch24 的 Val CIDEr-D=0.243791；B 停止26轮，最佳 epoch21=0.324313。来源：`C/*/epochs.jsonl.{epoch,selection,improved}`。根 `validation.json` 保存末轮，A=0.237092、B=0.322297，不能标成最佳 Val。A 在 epoch12 后改用4 worker/pinning，保留 checkpoint 状态但改变后续增强随机轨迹；来源 `A/06_Other_Experiments/experiments/required-20261125-loader4/loader-transition.json`。不是完全同数据顺序／随机轨迹的严格配对训练。

### 4.3 正式 Test4938

| 模型 | 样本 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | 截断 |
|---|---|---|---|---|---|---|
| A | 4938 | 0.040045 | 0.104044 | 0.265459 | 0.244736 | 57 |
| B | 4938 | 0.046410 | 0.112922 | 0.275357 | 0.323298 | 139 |

来源：`C/{caption-a,caption-b}/test_metrics.json`，键 `samples/scores/truncated/failed/missing`；预测 `test.jsonl`。两组无缺失、无推理失败、无空描述。CIDEr-D 差 +0.078562，约相对 +32.10%；这是该次运行的点估计，不是跨种子效应量。B 截断 139/4938，A 57/4938，改善词面指标与更高截断同时存在。

**证据充分**：本次固定 Test 上 B 四指标更高，两种课程指定自主结构都已正式训练。**初步支持**：网格 Transformer 整体路线值得保留。**未获支持**：收益由网格空间信息单独造成、B 全面减少错误、SCST 已提升质量。缺 B-global、多种子和正式视觉事实评价。

### 4.4 定性证据与反例

GT 用 `D/caption_manifest.jsonl:id` 连接；A/B 用 `C/*/test.jsonl:id`，单图分数 `test_metrics.json.per_sample[id]`。图片及方便阅读的 CSV 在 `reports/qualitative_analysis_2026-11-26/{images/,task1_cases.csv}`；这是本地额外材料，未在归档找到同一案例包。

| Test ID | 实际输出摘要／GT 对照 | 用来说明什么 |
|---|---|---|
| `food500_test_6807c5ff2e46b693a9e9ba75` | GT colcannon、mashed potatoes、kale、butter；A 补出 white fish/lemon；B 生成 potatoes/kale/butter，CIDEr A0.448470、B4.303425 | B 可改善食材细节；这是有意挑选最大正差，不代表平均成功率 |
| `food500_test_600d49c80c672791cd187e7c` | GT Bún riêu；A 保留该菜名及 noodles/tomato；B 错写 çiğ köfte 并重复 tomato slices，CIDEr A3.716329、B0.000111 | B 总体领先也有明显退化 |
| `food500_test_0d28d9f2deba9e2ef41c99fc` | GT raw crabs；A 写 pork belly、B 写 crabs，但 CIDEr A0.610703 > B0.515417；METEOR 则 B 更高 | 单一词面指标不保证关键食材正确；不据一个例子否定指标 |
| `food500_test_f269e7a1a1cca33dce9cac16` | GT bruschetta；A 重复 bread 并截断，B 不截断却写成 butter cake/strawberries | 终止正常、语言流畅也可能内容错误 |

这些判断首先是相对参考描述的差异，图像可见性要在制作案例卡时独立看图；不能把参考中出现的一切都当作肉眼必然可见。

一个可直接转为案例卡的完整输出（`food500_test_6807c5ff2e46b693a9e9ba75`，同上原始文件）：

> GT: A bowl of colcannon with mashed potatoes, chopped kale, and a piece of butter in the center.
>
> A: a bowl of colcannon with a large piece of white fish and some chopped green onions on the surface, a slice of lemon and some chopped green onions.
>
> B: a black bowl of colcannon made with mashed potatoes, and chopped kale, with a piece of butter on top.

对照失败输出（`food500_test_600d49c80c672791cd187e7c`）：B原文为“a plate of çiğ köfte made with tomato slices, tomato slices, lettuce, and tomato slices, served with tomato slices, and a saucer of tomato sauce.”。同屏放入这个反例，避免把整体均值领先解释为逐图胜出。

## 5. 任务二：自主结构化适配与预训练模型

### 5.1 历史路线与实际设置

| 路线 | 设计／训练 | 实际结果范围 |
|---|---|---|
| LegacyHybrid | 第五章旧 GRU／词级 SEP／边界重量；保留兼容实现，后被 V2 替换 | 旧设计与工程测试，无独立正式 Test |
| Hybrid V2 transfer | 冻结 ResNet18；49网格直接 cross-attention memory，**无视觉 Transformer Encoder**；2层类别级 Decoder；151食材类别升序生成；已消费类别状态+全局条件回归该项重量；独立五维整餐头 | seed42，最多30轮，实际18，最佳13；Test506 |
| 无迁移／scratch／骨干解冻 | 计划中的因果对照，未找到正式产物 | 尚未验证；不能补成“已有对照” |
| Original M0 | 固定 Qwen3-VL-4B-Instruct、P0、greedy512；不训练 | 历史 Test506，后续独立 Val 与诊断 |
| Existing LoRA L0 | 从 M0 加 LoRA，P0训练；语言 self-attention Q/K/V/O，r8/alpha16/dropout.05，5,898,240可训练参数，144模块；视觉塔冻结 | 2338训练、414选模，3轮/441更新，选checkpoint441；P0 Test506 |
| New LoRA L1 | 从同 M0 全新初始化 LoRA，以 P2训练；不是续训 L0 | 3轮/441更新；六组 Val完成，新 Test未完成 |

来源：`K/HYBRID_V2.md`；`N/hybrid-transfer/{run.json,epochs.jsonl}`；`N/qwen-lora/trainer/{run.json,best.json,trainer_state.json}`；`S4/REPORT.md`。Qwen 基座/Processor revision=`ebb281ec70b05090aa6165b016eac8ec08e71b17`；正式是 BF16、`quantization=none` 的 LoRA，不能称已做 QLoRA 或4-bit对照。

Hybrid：batch16/累积1、lr3e-4、StepLR；CE+训练标准化SmoothL1（食材重量、整餐），权重各1，Softplus保非负。选模顺序 Micro→Union MAE→标准化五MAE→Schema，容差1e-6；greedy128/max_items32。L0：batch1/累积16、lr2e-4、AdamW constant、weight decay.01、clip1、gradient checkpointing；每轮按 Micro→标准化五MAE→Schema 选模，greedy512，输入像素3136–200704、max_length4096。来源同上实际配置。Hybrid 根 `validation.json` 也是末轮18（F1 .299943），最佳13的F1 .308309须从epochs读取。

### 5.2 迁移到底证明了什么

`N/hybrid-transfer/run.json.transfer` 只复制 `visual.features.*`，`copied_tokens=0`；不复制全局投影、GRU、词嵌入或类别／回归头。源 A 的 `frozen_backbone=true`、`unfreeze_layer4_epoch=null`。运行源码 `reports/experiment_audit_2026-11-29/source_files/snapshot/{caption-a,hybrid-transfer}/foodlens/models.py:VisualEncoder.train` 同时冻结梯度与 BatchNorm 统计。因此，**按配置与源码推断，被复制的 CNN 未在 Caption 训练中发生适配**，仍相当于原 ImageNet 表征。权重未归档，未逐张量证明恒等，不能省略“推断”。

**结论：完成从 Caption 框架到结构化输出的模型适配和视觉权重加载，任务一知识迁移的实际收益未获支持。** 不仅缺无迁移对照，当前迁移参数本身也没有可识别的任务一学习干预。旧计划 A0/A1/A2（含 GRU迁移）不能套用到当前 V2。需未来设计真正更新的源表征和同 ImageNet 初始化控制。

### 5.3 历史正式 Test506：名称、结构和食材重量

以下三方都使用同一原 Test。来源：`N/hybrid-transfer/test_metrics.json`、`N/qwen-pair/original_metrics.json`、`N/qwen-lora/test_metrics.json`；原始预测对应 `test.jsonl/original.jsonl`。L0 `qwen-lora/test.jsonl` 与 `qwen-pair/finetuned.jsonl` 字节完全一致，是同一结果的复用，不是两个独立重复。

| 模型 | Precision | Recall | Micro F1 | Sample Macro F1 | TP/FP/FN | JSON / Schema | 截断 |
|---|---|---|---|---|---|---|---|
| Hybrid V2 | 39.170% | 39.015% | 39.092% | 51.818% | 689/1070/1077 | 100.000% / 100.000% | 0.0 |
| Original/P0 | 46.154% | 6.795% | 11.846% | 6.886% | 120/140/1646 | 100.000% / 100.000% | 0.0 |
| L0/P0 | 59.626% | 54.190% | 56.778% | 66.122% | 957/648/809 | 100.000% / 100.000% | 0.0 |

| 模型 | Matched MAE g / MSE g² / 条目 | Union MAE g / MSE g² / 条目 | 匹配真值覆盖率 |
|---|---|---|---|
| Hybrid V2 | 24.675 / 1343.935 / 689 | 38.278 / 3309.763 / 2836 | 39.015% |
| Original/P0 | 31.254 / 1518.022 / 120 | 50.475 / 5327.231 / 1906 | 6.795% |
| L0/P0 | 19.713 / 880.618 / 957 | 27.992 / 2197.056 / 2414 | 54.190% |

来源键：`name_micro_*/name_macro_f1/tp/fp/fn/json_valid_rate/schema_valid_rate/truncation_rate`、`weight_matched/weight_union/matched_truth_coverage`。Original 的合法空且五字段全零为 **428/506=84.585%**：本轮从 `N/qwen-pair/original.jsonl` 的 raw 直接解析核对，与 `reports/experiment_audit_2026-11-29/original_qwen_statistics.json` 一致；不是解析器把有效答案替换成零。Hybrid/L0 此历史 Test 无空记录。

### 5.4 历史 Test506：五项整餐 MAE 与 MSE

| 字段（MAE单位 / MSE单位） | Hybrid V2 MAE / MSE | Original/P0 MAE / MSE | L0/P0 MAE / MSE |
|---|---|---|---|
| 总重 (g / g²) | 60.091 / 7843.376 | 172.123 / 51242.810 | 49.239 / 6926.113 |
| 热量 (kcal / kcal²) | 92.444 / 19555.621 | 221.285 / 89544.836 | 88.650 / 18189.910 |
| 蛋白质 (g / g²) | 8.455 / 164.451 | 15.047 / 556.176 | 6.217 / 128.698 |
| 脂肪 (g / g²) | 6.327 / 107.342 | 11.224 / 302.450 | 5.891 / 94.788 |
| 碳水 (g / g²) | 7.985 / 131.533 | 20.592 / 808.906 | 6.411 / 106.051 |

来源键：上述三份 metrics 的 `totals.<field>.{mae,mse,count}`，每项 count=506。课程要求的 MSE 全部保留。L0 相对 Hybrid 的名称 F1 +17.686pp，但热量 MAE 只减少约3.795kcal；识别改善不能等同于所有定量问题解决。L0 此次五项 MAE/MSE 均低于 Hybrid，没有总体数值维度支持 Hybrid 优胜，个例反转则说明平均排名之外仍有失败。

### 5.5 历史 Test506：任务二四文本指标

| 模型 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| Hybrid V2 | 0.604259 | 0.419122 | 0.761833 | 0.623627 |
| Original/P0 | 0.240142 | 0.238512 | 0.565638 | 0.077473 |
| L0/P0 | 0.649227 | 0.445869 | 0.812349 | 1.025307 |

来源键 `text.scores.*`。完整 JSON 的公共键、格式与数值模式也贡献词面分数；Original 大量空记录而 ROUGE-L 仍约 .566，足以说明格式／文本重合与食材／营养正确必须分开。

**证据充分（该次运行）**：L0 主要点估计优于 Original 和 Hybrid；自主 Hybrid 已完成全样本端到端预测。**初步支持（外推层面）**：领域适配有价值，仍需多种子和新冻结 Test。历史 Test 没有找到相应图片级差值区间，不能借后续 Validation 区间替代 Test 显著性。

### 5.6 定性案例：自主能力与大模型不足同时展示

数据源 `N/*` 原预测和 `D/annotations/test.jsonl`；方便查看的本地额外材料 `reports/qualitative_analysis_2026-11-26/{task2_cases.csv,task2_error_analysis.csv,images/}`，CSV按 `sample_id`、`ground_truth/*_parsed` 连接。固定随机加目的抽样，不估总体成功率。

| Test ID | 既有预测与参考的对照 | 研究价值 |
|---|---|---|
| `dish_1556575327` | GT sprouts/olives/celery，152g/103.3kcal；Hybrid、L0名称全对，但总量分别106.9g/129g、热量分别95.7kcal/60kcal；Original空零 | 识别正确也会有份量和营养偏差；不把F1=1当全部成功 |
| `dish_1562790775` | GT bell peppers/cucumbers/radishes；Hybrid三类全对，L0仅 spinach(raw)，样本F1为1与0 | LoRA总体领先不代表每图胜出，自主模型有独立正确能力 |
| `dish_1565986733` | GT7类、287g/387.9kcal；Hybrid151.6g/177kcal，L0261g/182.5kcal | 重量接近不意味着热量接近，复杂食材识别仍难 |
| `dish_1558375886` | GT almonds/sausage/grapes、1050.5kcal；名称均认对，Hybrid376.7kcal、L0700kcal | 高能量长尾低估；单图绝对误差不是MAE |
| `dish_1561148042` | Original非空但把多项统一100g、总500g/1000kcal；GT245g/370.8kcal | 去掉空输出后仍有数值刻板估计，不是Prompt即可解决一切 |

## 6. 补充研究：从异常诊断到 Prompt／LoRA 对照

### 6.1 E1–E4 的假设与证据链

| 条件 | 样本／结果 | 支持的结论与边界 |
|---|---|---|
| E1 原P0 greedy复现 | 12例，9空/3非空；raw与Token 12/12复现历史 | 可复现的模型输出行为，不是偶发解析故障 |
| E2 自然语言描述 | 12/12非空、12种文本，EOS、无截断 | 受测图上有基本视觉响应，不证明精确营养识别 |
| E3 一般结构化改写 | 12/12相同空记录 | 普通改写仍可失败，P0不是唯一触发条件 |
| E3b 组合式完成要求 | 12/12合法非空，sample-F1 .5278，重量MAE25.92g、热量44.80kcal | 完整数值Schema可被同基座完成；有意抽样12例不能进入正式总体排名 |
| E4 固定E3b换图 | 6/6跟随替换图的输出，raw/Token核对 | 这些条件下图像影响输出；不证明数值确由图像估准 |
| E3c/E5/E6 | 未触发／未执行 | 不可报告简化Schema、采样或同E3b新LoRA成绩 |

来源：`P/external_reports/gpu_validation_2026-11-29/E1_seed42/comparison_with_historical.md`、`.../E2_E3/comparison.md`；`E/{final_conclusion.md,experiment_comparison.csv,evidence/E4_paired_analysis.json,evidence/input_pair_audit.json}`。诊断12例来自已看过的 Test，有意覆盖空／非空／LoRA优秀样本。汇总CSV有66行，但最后一轮新增仅E3b12+E4六；不能说66次独立新实验。

E3b多句共同改变，只支持提示条件的整体行为差异，不能锁定某一句的单独作用；部分场景臆测仍在。两个苹果诊断例 `dish_1558639440/dish_1558635546` 真值重量不同却同预测150g/100kcal，见 `E/evidence/E3b/predictions.jsonl`，可说明数值分辨不足。

### 6.2 Stage1：失败的 P1 不能略过

P0为字段／单位／有限非负要求；P1-Core-v1追加尽力完成、避免空、严格视觉证据和不虚构隐藏食材。Stage1 先4例 sanity、再48例、再414 Val；A/B/C/D在此分别指 M0P0/M0P1/L0P0/L0P1。后续 Stage3/4 的B/D改为P2，不能仅按字母跨阶段合表。

完整414：Original P0→P1，Micro 11.302%→3.755%，空率78.986%→91.304%，重量MAE208.432→233.833g、热量264.031→288.339kcal。配对Micro差 −7.547pp，95%CI [−10.065,−5.201]。L0 P1 49.6681%略低于P0 50.3885%，差−0.720pp CI[−1.891,+0.389]。来源 `S1/comparison414.csv`、`S1/bootstrap/paired_bootstrap.csv`、`S1/REPORT.md`。

Original 原87个合法非空中58个转空，仅新增7个空→合法非空，3个命中真值；来源 `S2/REPORT.md` 的“上一轮补充离线分析”和 `S2/offline_round1/`。支持完成要求与严格视觉约束可能存在行为权衡；多句同时变化，不唯一归因于“不要幻觉”一句。

### 6.3 Stage2：P0–P4 探索及 P2 选择

| Prompt | 设计干预 |
|---|---|
| P0 | 原任务字段、数值单位和格式 |
| P1-Core-v1 | 完成要求 + 严格视觉证据 + 不虚构隐藏食材 |
| P2-Completion | P0 + 有食物时尽力预测；不因不确定而给空／全零，只有无法识别食物才空 |
| P3-Granularity | 在 P1 基础上允许有依据的宽泛类别 |
| P4-E3b | 完整历史 E3b 组合模板整体替换 |

来源 `S2/REPORT.md`、`S2/selection_rules.json` 与该运行 Prompt 文件。该组有明确语义差异，但不是每对都只有一句变化的完全正交消融。

| 同48 Val | Micro F1 | Sample Macro | Schema | 合法空率 | Schema失败数 | 重量MAE g | 热量MAE kcal |
|---|---|---|---|---|---|---|---|
| P0 | 11.429% | 10.000% | 100.000% | 79.167% | 0 | 196.250 | 230.340 |
| P1-Core-v1 | 2.083% | 2.083% | 97.917% | 91.667% | 1 | 212.583 | 254.310 |
| P2-Completion | 26.148% | 27.900% | 95.833% | 22.917% | 2 | 83.667 | 137.194 |
| P3-Granularity | 19.008% | 16.979% | 97.917% | 58.333% | 1 | 149.688 | 209.506 |
| P4-E3b | 25.574% | 30.142% | 64.583% | 0.000% | 17 | 76.771 | 142.477 |

来源 `S2/comparison48.csv`，字段见表头。预设门槛：空率至少降20pp、Micro至少升5pp、Macro不降、Schema≥95%、重量／热量MAE≤P0的110%；P2/P3通过，按Micro优先选P2。P4虽无合法空记录，却17/48 Schema失败，不能称100%任务完成。P2扩展复用48旧预测、追加366，完整414 Micro23.988%，剩余366为23.737%（P0剩余366为11.288%）；来源 `S2/expansion/comparison414_and366.csv`、`integrity.json`。366仍是开发Validation，不是独立Test。

### 6.4 Stage3/4：同一414 Validation的完整六组矩阵

M0=未微调基座，L0=P0训练的Existing LoRA，L1=从同基座新初始化、P2训练的New LoRA。以下六组均独立推理协议；A–D复用相同历史开发预测，E/F补充生成，不是六次新训练。

| 指标 | A M0/P0 | B M0/P2 | C L0/P0 | D L0/P2 | E L1/P0 | F L1/P2 |
|---|---|---|---|---|---|---|
| Micro F1 | 11.302% | 23.988% | 50.389% | 49.849% | 50.493% | 50.895% |
| Sample Macro F1 | 8.590% | 23.805% | 56.647% | 55.775% | 56.582% | 57.491% |
| Precision | 44.574% | 34.644% | 53.728% | 53.592% | 52.127% | 52.285% |
| Recall | 6.472% | 18.346% | 47.440% | 46.595% | 48.959% | 49.578% |
| JSON合法 | 100.000% | 99.758% | 99.275% | 99.517% | 99.758% | 99.275% |
| Schema合法 | 100.000% | 96.860% | 99.275% | 99.517% | 99.758% | 99.275% |
| 合法空率 | 78.986% | 25.845% | 0.000% | 0.000% | 0.000% | 0.000% |
| 截断率 | 0.000% | 0.242% | 0.725% | 0.483% | 0.242% | 0.725% |
| TP / FP / FN | 115 / 143 / 1662 | 326 / 615 / 1451 | 843 / 726 / 934 | 828 / 717 / 949 | 870 / 799 / 907 | 881 / 804 / 896 |
| 合法空 / 合法非空 / 无效 | 327 / 87 / 0 | 107 / 294 / 13 | 0 / 411 / 3 | 0 / 412 / 2 | 0 / 413 / 1 | 0 / 411 / 3 |

来源 `S4/comparison414.csv`（样本414，所有组 missing_predictions=0）、`S4/matrix414/{A,B,C,D,E,F}/metrics.json`。合法空／合法非空／无效三项合计每组414；无效不能藏进“非空成功”。

| MAE（重量/营养g；热量kcal） | A M0/P0 | B M0/P2 | C L0/P0 | D L0/P2 | E L1/P0 | F L1/P2 |
|---|---|---|---|---|---|---|
| 总重 | 208.432 | 107.684 | 61.019 | 65.246 | 62.321 | 61.529 |
| 热量 | 264.031 | 169.436 | 106.079 | 109.837 | 100.944 | 104.755 |
| 蛋白质 | 20.065 | 12.622 | 7.752 | 8.005 | 7.644 | 7.358 |
| 脂肪 | 13.783 | 11.475 | 7.219 | 7.282 | 7.030 | 7.023 |
| 碳水 | 22.178 | 24.561 | 7.089 | 7.470 | 6.991 | 6.972 |

| MSE（重量/营养g²；热量kcal²） | A M0/P0 | B M0/P2 | C L0/P0 | D L0/P2 | E L1/P0 | F L1/P2 |
|---|---|---|---|---|---|---|
| 总重 | 70947.471 | 25162.447 | 8093.870 | 10166.681 | 8794.210 | 8289.244 |
| 热量 | 111895.789 | 52155.292 | 24689.523 | 26356.255 | 22088.355 | 23868.792 |
| 蛋白质 | 803.135 | 358.113 | 176.288 | 176.915 | 234.963 | 149.127 |
| 脂肪 | 336.195 | 314.999 | 121.812 | 122.649 | 118.499 | 116.507 |
| 碳水 | 900.591 | 1075.002 | 118.457 | 130.329 | 116.298 | 121.434 |

来源 `S4/matrix414/*/metrics.json.totals`，每字段 count=414。P2 对 Original 不只是收益：Precision44.574→34.644%，Schema100→96.860%，碳水MAE22.178→24.561g、MSE900.591→1075.002g²。L1/P0 蛋白质MAE略低于L0/P0，但MSE234.963高于176.288g²，需保留尾部不利结果。

| 六组Val食材重量 | A M0/P0 | B M0/P2 | C L0/P0 | D L0/P2 | E L1/P0 | F L1/P2 |
|---|---|---|---|---|---|---|
| Matched MAE g | 38.437 | 34.822 | 22.492 | 23.019 | 23.156 | 23.084 |
| Matched MSE g² | 2244.824 | 2248.849 | 1246.553 | 1309.200 | 1315.204 | 1330.395 |
| Matched 条目数 | 115 | 326 | 843 | 828 | 870 | 881 |
| Union MAE g | 52.095 | 52.374 | 31.204 | 32.560 | 30.700 | 30.771 |
| Union MSE g² | 5433.005 | 5196.120 | 2349.720 | 2517.500 | 2294.793 | 2324.152 |
| Union 条目数 | 1920 | 2392 | 2503 | 2494 | 2576 | 2581 |

来源 `weight_matched/weight_union`。P2使Original匹配覆盖增加，但Union MAE52.095→52.374g没有随整餐重量MAE同步改善，说明“更愿意预测”还伴随多检和名称错配。

**材料范围限制**：六组独立 `metrics.json/metrics414.json` 中没有BLEU-4/METEOR/ROUGE-L/CIDEr-D字段。训练每轮Validation保存的四文本指标属于训练内上下文，不等于六组独立矩阵四文本已齐全。历史正式Test三方四文本完整，不应因此抹掉已有结果；六组开发矩阵的四文本覆盖仍需补充。

### 6.5 配对 Bootstrap 与交互

来源 `S4/bootstrap/paired_bootstrap.csv`，字段 `contrast,metric,estimate,ci95_low,ci95_high`；早期交互亦见 `S3/bootstrap/paired_bootstrap.csv`。seed42，图片级有放回10,000次，六组共享10000×414索引；每次按抽中图的TPFPFN重算Micro，保留重复图权重，取差值percentile 2.5/97.5%。不是独立区间相减；F1原0–1差×100转为百分点。

| 研究问题／比较 | Micro F1差 pp [95%CI] | 关键补充结果 | 证据判断 |
|---|---:|---|---|
| Original改Prompt，B−A | +12.686 [10.398,15.096] | 重量MAE−100.749g；热量−94.596kcal；Precision−9.930pp；碳水MAE+2.383g [0.478,4.285] | 开发Val中证据充分，收益和代价并存 |
| 固定P2的LoRA收益，D−B | +25.861 [22.933,28.787] | 重量−42.437g [−52.708,−32.620]；热量−59.599kcal [−76.383,−43.325]；五项MAE区间均低于零 | 充分支持该Val上的独立任务适配收益 |
| L0换Prompt，D−C | −0.539 [−1.866,0.807] | 重量+4.227g [0.077,8.674]，五MAE点估计均恶化 | 没有稳定改善证据 |
| Prompt×LoRA，(D−C)−(B−A) | −13.225 [−16.250,−10.341] | Macro交互−16.086pp | 支持性能层面的Prompt边际收益减弱，不证明内部知识机制 |
| 固定P2改训练Prompt，F−D | +1.046 [−0.573,2.696] | Macro+1.716pp [0.177,3.323]，Recall+2.983pp；蛋白MAE−0.647g [−1.238,−0.055] | 部分指标初步支持，主Micro不能确证 |
| 固定P0改训练Prompt，E−C | +0.105 [−1.544,1.741] | 热量MAE−5.135kcal [−10.218,−0.426]；蛋白MSE更高 | 不支持全面优胜 |
| L1推理Prompt，E−F | −0.402 [−1.688,0.885] | 五MAE差区间均跨零 | 未观察到强依赖证据；不等于证明等价 |
| 新方案对旧方案，F−C | +0.507 [−1.127,2.131] | Recall+2.138pp；五MAE差区间跨零 | F仅为开发候选，不能宣布全面替换 |
| 训练Prompt×推理Prompt，(F−E)−(D−C) | +0.941 [−1.001,2.910] | Macro交互+1.781pp，95%CI下界仅+0.007pp，且未多重校正 | 主Micro交互尚不足以确证 |

区间只反映固定模型在这批图片重采样的变动，不涵盖训练种子、Prompt搜索、选模和重复查看Validation的偏差；无多重比较校正。区间跨零不是“两个模型等价”。D−B也不能全部解释为更强视觉辨识，可能同时涉及完成行为、名称映射、数值先验，尚无模块分解证据。

### 6.6 L0/L1 的控制条件与不可混用的分数

`S4/REPORT.md`“新旧实际训练条件”、`epoch_comparison.csv`、`sequence_audit.json`、`E_reuse_check.json`及`l1/trainer/checkpoint-441/`表明：同基座／Processor、同Train/Val哈希、同seed42、3轮441更新、BF16无量化、相同LoRA范围、优化器和batch。改变的是训练Prompt；两者Validation生成选模均用P0，teacher-forced loss分别用P0/P2。P2完整序列Train最大589、Val585，未截target、assistant-only及EOS监督审计通过。L1运行信息按实际的checkpoint／训练状态与匹配审计定位，未提供根级run文件。

训练内P0选模：L0末轮F1=.496411、L1=.508910；独立推理C=.503885、E=.504933。Trainer Accelerate BF16 forward包装与独立PEFT上下文不同，greedy可能改变；E复用判定False后实际独立生成。不能混选更有利的分数，也不能把L1训练内与独立C差当受控收益。两条件loss不同Prompt，不能直接按loss高低排名。

### 6.7 诊断与Prompt案例

| ID／范围 | 对照与含义 | 原始证据 |
|---|---|---|
| `dish_1566934085` / Val | P0空；P2命中bok choy、cauliflower；P4宽泛名称损失精确匹配 | `S2/sample_diagnostics48.jsonl`、`S2/validation48/*/predictions.jsonl`；图 `A/02_Datasets/representative_samples/images/val/dish_1566934085.png` |
| `dish_1566934366` / Val | pizza 对 cheese pizza；名称粒度影响精确匹配 | 同上；不能擅自放宽主指标 |
| `dish_1561576954` / Val | P3复合菜名与GT原子食材不一致 | 同上；不自动等同视觉幻觉 |
| `dish_1561577731` / Val | P4在每item添加额外营养字段，Schema失败 | 同上；非空不等于合规 |
| `dish_1566934455/dish_1561737293` / Val | D的512token截断解析失败 | `S3/INTERPRETATION.md`、`S4/matrix414/D/predictions.jsonl`；失败保留、不重试修补成绩 |

## 7. 其他实验与失败：研究结果和工程结果分开

| 内容 | 实际证据 | 可陈述的结果／不可外推内容 |
|---|---|---|
| GPU部署smoke | `A/06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md` §5 | A/B/B-global/Hybrid/SCST各4更新、LoRA2更新，真实前反向与恢复通过；不是正式质量对照 |
| CUDA首次失败 | 同上§6及logs | 确定性3D CE触发nll_loss2d、eval cuDNN GRU不能反传；展平CE与SCST局部禁cuDNN后回归通过，不是首次即成功 |
| 指标identity control | 同上§4、`resources/metrics-control.json` | BLEU≈1、METEOR/ROUGE=1、CIDEr=10，验证指标后端，不放模型排名 |
| 输入／调度优化 | `A/06_Other_Experiments/experiments/required-20261125-loader4/{loader-benchmark.json,gpu-throughput.json,ACCELERATED_HANDOFF.md}` | input99.62→280.25 samples/s；512训练短测2重复3.05×；A/B各2048样本并发总吞吐1.89×；不是独占全量训练加速 |
| CPU缓存 | `foodlens_engineering/CAPTION_CACHE_FIXES.md` | tiny/batch4/FP32/满64token，A61.02→10.67ms、B95.09→43.38ms；正式缓存关闭，GPU收益未测，不改变CE |
| Prompt性能试探 | `S2/REPORT.md`性能章节、`S2/performance/` | 固定6次生成并发一致；batch2有效Token/JSON不一致被弃用，正式逐图API；不能牺牲协议一致性宣称加速 |
| New LoRA工程失败 | `S4/E_reuse_check.json`、CPU日志 | 训练内预测不能冒充独立E，已独立执行；初次测试错误保留 |
| Stage5准备失败 | `K/STAGE5_TEST_PREPARATION.md` | 首次大权重一次性哈希退出137，改流式哈希后准备完成；不是模型OOM或新Test推理失败 |
| 超参／增强／预训练对照 | `A/EXPERIMENT_INDEX.csv:EXP-075`、实际run与历史设计材料 | 使用过水平翻转、预训练骨干、固定超参；没有独立网格搜索、增强消融、多骨干正式结果 |

## 8. 当前最可信的结论与未完成问题

| 命题 | 分级 | 汇报允许的表述 |
|---|---|---|
| A/B两种自主模型及四指标正式Test完成 | 证据充分 | 课程任务一有真实训练／独立评价，B本次四指标领先且截断更多 |
| 网格空间信息单独导致提升 | 尚未验证 | 需B-global及其他控制，不能由A/B整体差推导 |
| 自主V2结构化预测与L0领域适配完成 | 证据充分 | 同一历史Test有完整名称、重量、五维数值、结构和四文本指标 |
| Caption知识迁移已提升任务二 | 未获支持 | 无有效对照且复制骨干未适配，当前仅证明入口／模型适配运行 |
| Original差仅由Prompt造成 | 未获支持 | Prompt修正改善，但固定P2仍有LoRA收益，且数值／精确名称问题仍在 |
| Prompt修正和LoRA各有作用 | 证据充分，限定开发Val | 有同图完整矩阵和配对区间；不能替代新Test确认 |
| P2训练的新L1全面优于L0 | 未获支持 | 部分Recall／Macro趋势，主要Micro区间跨零且有不利MSE |
| 微调后明显依赖匹配Prompt | 未获支持 | 本次P0/P2未见强Micro依赖证据，但没有等价性检验／广泛Prompt扰动 |
| SCST、Judge与人评已有正式研究成果 | 尚未验证 | 核心实现／SCST smoke存在，正式对照、评分一致性未完成 |
| 知识编辑启发的多维评价已开展 | 尚未验证 | 仅后续研究设想，不归入已完成成果 |

Stage5截至截止日只准备完成：A/C可复用历史P0 Test506，B/D/E/F缺4×506=2024条新预测，新六组Test未完成；见 `S5/preparation_status.json`、`K/STAGE5_TEST_PREPARATION.md`。12张历史Test进入后续诊断，计划另报排除已知诊断的494子集，也不能保证绝对未接触。完整开放问题与证据等级见 [05_EVIDENCE_AND_OPEN_ISSUES.md](05_EVIDENCE_AND_OPEN_ISSUES.md)。

## 9. 实验索引覆盖核对（避免遗漏与重复计数）

归档75条包含条件级、重复汇总、诊断、工程和计划，并非75次独立训练。对照 `A/EXPERIMENT_INDEX.csv`：

| 索引条目 | 本文位置／处理 |
|---|---|
| EXP-001–002 | §4 A/B正式训练与Test |
| EXP-003–006 | §5 Hybrid、Original、L0；004/006同一LoRA Test复用 |
| EXP-007 | §4.2 A暂停／worker迁移历史，不新增正式模型 |
| EXP-008–019 | §6.2 Stage1 sanity4/48/414四组，完整414优先，不将小样本当总体 |
| EXP-020–030 | §6.3 P0–P4筛选与414/366扩展，重叠样本明确 |
| EXP-031–040 | §6.4 六组矩阵，Stage3与Stage4 ABCD复用，不重复算独立证据 |
| EXP-041–046 | §6.6 L0/L1逐轮训练内Val，区别独立矩阵 |
| EXP-047–052 | §6.1 E1–E4及未执行条件分支 |
| EXP-053–054 | §3数据冻结与审计，01进一步展开 |
| EXP-055–057 | §7指标／加载／Prompt推理性能 |
| EXP-058–062 | §6.2–6.6 Bootstrap、Prompt筛选、选模、交互，非额外训练 |
| EXP-063–070 | §7各部署smoke，含早期qwen-lora-short-initial，不列正式效果 |
| EXP-071–072 | §7 CUDA首次失败、缓存与Legacy兼容 |
| EXP-073–075 | §8 Stage5待执行、SCST/Judge未完成、其余历史规划 |


归档说明：本文中的 `reports/` 证据路径保留原实验定位；完整归档不随 Git 提交。已提交的精简证据、来源哈希及领取说明见[实验依据](../experiments/midterm-20261202/README.md)。
