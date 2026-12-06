# FoodLens 项目研究成果总览

**分析截止：2026年12月2日。** 本文面向没有参与前期开发的读者，按研究问题组织项目全貌；完整指标、证据强度及汇报取舍分别见 [02 实验结果](02_EXPERIMENT_RESULTS_AND_FINDINGS.md)、[03 汇报策略](03_MIDTERM_PRESENTATION_STRATEGY.md)、[04 图表规划](04_FIGURES_AND_TABLES_PLAN.md)、[05 证据与问题](05_EVIDENCE_AND_OPEN_ISSUES.md)。本轮仅分析已有文件与离线统计，没有训练、模型推理、修改评价协议或制作最终幻灯片。

## 1. 项目在解决什么问题

FoodLens 研究单张食物 RGB 图像的两种输出：先生成可读的自然语言描述，再生成包含食材名称、单项重量和整餐营养的 JSON 膳食记录。两任务共享“图像中有什么”的视觉识别问题，任务二进一步要求把识别结果转化为有单位、有结构、能够逐项评价的数值记录。描述流畅、JSON 合法、食材正确和数值准确是不同能力，项目的实验应分别回答这些问题。

目前最扎实的成果是：完成两种自主 Caption 模型的正式训练和全量 Test；完成类别级 Transformer Hybrid 的结构化预测以及与原始/LoRA 多模态模型的历史 Test 对照；发现“合法但内容为空”的大模型基线失效，并通过诊断、Prompt 对照和配对统计说明，改进指令后领域微调仍有独立收益。尚不能声称任务迁移增益已被证实，也不能声称新 Prompt 训练已稳定超越旧 LoRA。来源：`C/{caption-a,caption-b}/test_metrics.json`，`N/{hybrid-transfer,qwen-lora}/test_metrics.json`，`N/qwen-pair/original_metrics.json`，`S4/bootstrap/paired_bootstrap.csv`；下节定义所有前缀。

### 1.1 本文的证据路径

所有代码式路径均相对**仓库根目录**。定义下列精确目录缩写，后文如 `C/caption-a/run.json` 即由此前缀直接展开；链接则相对本文所在 `docs/midterm/`，可以直接打开。

| 缩写 | 仓库相对目录及可点击入口 |
|---|---|
| `A` | [FoodLens_Midterm_Archive_20261202/FoodLens_Midterm_Archive/](../experiments/midterm-20261202/README.md) |
| `C` | `A/03_Task1_Image_Captioning/artifacts/required-20261125-accelerated/`；[Caption A运行](../experiments/midterm-20261202/README.md) |
| `N` | `A/04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated/`；[Hybrid运行](../experiments/midterm-20261202/README.md) |
| `P` | `A/05_Prompt_LoRA_Experiments/` |
| `E` | `P/external_reports/final_qwen_diagnosis_2026-11-29/`；[诊断结论](../experiments/midterm-20261202/README.md) |
| `S1` | `P/artifacts/prompt-validation-20261201-stage1/validation414/run-20261201T143334Z/` |
| `S2` | `P/artifacts/prompt-diagnostics-round2/run-20261201T162853Z/` |
| `S3` | `P/artifacts/prompt-lora-stage3/run-20261201T170209Z/` |
| `S4` | `P/artifacts/prompt-lora-stage4/run-20261201T173528Z/`；[六组研究报告](../experiments/midterm-20261202/README.md) |
| `S5` | `P/artifacts/stage5-test/` |
| `X` | `A/06_Other_Experiments/experiments/` |

总体导航是 [实验索引](../experiments/midterm-20261202/README.md) 和 [归档状态](../experiments/midterm-20261202/README.md)。索引条目不等于彼此独立的训练：部分条目是同一模型的不同划分、诊断条件或同一预测的复用。判断结果以对应原始运行、预测和指标为准。

### 1.2 课程目标与小组研究计划

课程任务一占50分，要求至少新实现两种指定结构、使用至少三种指定指标；任务二占30分，要求比较任务一模型适配与微调多模态模型，报告文本指标、F1和MSE；选做三选二合计20分。小组选择 A/B、四文本指标、SCST 和 LLM-as-Judge。中期要求设计、原型、已完成工作和初步结论；课程未强制 Web 界面。来源：[课程要求](../COURSE_REQUIREMENTS.md) §一至五。

第五章是组内设计，不能与教师要求混为一谈。方案中的骨干型号、LoRA范围、B-global、迁移消融和硬件配置都是小组选择。开题方案原计划 GRU 混合模型及 A0/A1/A2 迁移分组，实际正式任务二已经切换为 Hybrid V2；SCST/Judge 虽有实现，正式研究还未完成。来源：[技术方案](../report/proposal/sections/technical_plan.tex)“自主混合预测架构与参数迁移”“训练优化与多模态评价”，[Hybrid V2说明](../../foodlens_engineering/HYBRID_V2.md)，`A/PROJECT_STATUS.md`。

根 README 和工程 IMPLEMENTATION_STATUS 中“仅 Windows CPU、尚无真实训练”的文字对应早期代码验证快照。归档的 Linux/CUDA 正式运行及 Test 结果构成后续证据，本文按这两类材料各自时间和适用范围解释，不将旧状态当成当前结论。

## 2. 数据工程为什么影响研究可信度

两任务不是同一数据集上的简单换输出：Caption 使用 Food-500 Cap 的冻结派生清单；结构化任务使用教学云提供的 Nutrition5k 课程派生包。没有发现 OmniFood8K 或其他外部数据被用于正式训练的独立结果。Notebook、调研文献或方案中提到的数据不能算实际实验输入。来源：`A/02_Datasets/FoodLens/data/{README.md,sources.json}`，`A/EXPERIMENT_INDEX.md` EXP-075。

### 2.1 Food-500 Cap：先解决配对与泄漏，再谈模型分数

标注来自官方 `aaronma2020/Food500-Cap@a32dfe90c01801231aad92c59f6bebe8a8e0dfe6`，图片来自固定社区 `advancedcv/Food500Cap@1b2e0cb098ef3d58584f80bde015207c5a3d00c7`。官方 JSON 为19880条训练、4940条测试；社区为19877/4938，与上游 README 的训练计数并不完全相同。项目以固定版本与实际样本身份为依据。来源：[最终数据验收](../reviews/FOOD500_MANIFEST_FINAL_20261124.md) §2，`A/02_Datasets/FoodLens/data/sources.json`。

真正重要的处理包括：

- 逐条按原划分、完整文件标识、类别与完整 Caption 建立唯一配对。779条异常经固定 Unidecode 转写后的完整匹配确认；没有按行号或文本模糊相似度配图。
- 官方总24820条中，5条缺少可确认图片；发现126个跨原 Train/Test 的确定性重复组，保留 Test、排除训练侧。最终派生24689条，官方原始标注不改写。
- 原 Train 内合法多 Caption 保留，重复图片整体分组后按类别生成约10%的 Val，seed42。文件字节/RGB像素哈希用于确定性去重；这不等于已排除全部感知近重复。

来源：同验收报告 §3–5；`A/02_Datasets/FoodLens/data/caption_data_lock.json` 的 `source_revision/splits/seed`。这些措施关系到身份正确和训练测试隔离，比路径后缀、内容寻址目录等工程细节更值得汇报。

| 冻结划分 | Caption行数 | 唯一图片数 | 研究用途 |
|---|---:|---:|---|
| Train | 17758 | 17747 | 监督训练、词表、SCST奖励统计 |
| Val | 1993 | 1990 | 选模与开发 |
| Test | 4938 | 4938 | 正式 Caption 评价 |

来源：`A/02_Datasets/FoodLens/data/caption_data_lock.json.splits`；本轮直接解析 `caption_manifest.jsonl` 复核一致。Manifest SHA-256 为 `9d85e824a84a87e3c790dec34e8df8064586d1d368b3dc6d8a0ffc7d8d417485`，与锁一致。清单每行保留 `id/image/caption/official_filename/sha256/duplicate_group/split`；Val ID可保留原train前缀，最终划分看 `split`。

词表仅用 Train 拟合，共4210项含特殊符号。训练长度上限64 Token包含EOS，4条训练描述超限、最长74；Val/Test参考分别最长63/64。不能用验证测试扩词来消除未见词，也不能把4938测试集与原4940或不同论文协议直接排名。来源：`C/caption-a/run.json.vocab/length_audit`；最终数据验收 §6–7。

### 2.2 Nutrition5k：原始划分、未见食材与数值目标

课程包固定 Train2338、Val414、Test506，共3258条；这是本项目实际规模，不能套用完整官方 Nutrition5k 的规模或传感器条件。标注每行 `dish_id/split/image/target`，目标有 `items[{name,weight_g}]` 及整餐 `total_weight_g/total_calories_kcal/protein_g/fat_g/carbohydrate_g`；质量单位g，热量kcal。来源：[数据说明](../../data/README.md)“任务二”，`A/02_Datasets/FoodLens/data/annotations/{train,val,test}.jsonl`。本轮三份文件的行数和SHA-256均与 `sources.json.nutrition.splits` 相同。

训练统计和食材映射只用 Train。实际151种训练食材加4个特殊 Token，词表长155；Val有5种未见类、涉及32图，Test有3种未见类、涉及9图。未见类别真值继续计入评价，不扩训练词表。来源：`N/hybrid-transfer/run.json.ingredient_vocabulary.tokens`，[数据验收](../reviews/DATA_MANIFEST_ACCEPTANCE_20261124.md) §2.2；本轮原JSONL重算确认。

三划分并非同分布复制：单食材样本分别770/2338、78/414、175/506，Val组合更复杂；不能把Val和Test分数差当成模型变化。单图食材重量之和与整餐重量相差大于0.1g的数量为1214/296/260，项目保留这些原始目标，未强行改成相等。来源：同验收 §2.2 的食材数表；各JSONL `target.items/total_weight_g`，本轮统计复核。

历史严格审计覆盖 Schema、有限非负数、路径、ID及全部RGB解码，未发现相同字节/像素图像重复；另发现536对跨划分dHash近重复候选，涉及348个ID，缺少餐次/拍摄关系表及完整人工裁定。相同营养标签也不证明同图或同餐。因此可以报告确定性重复检查通过，不能声称一切同源关系已排除。来源：同验收 §3。

### 2.3 冻结带来的复现能力与剩余缺口

实际训练留存 manifest/标注哈希、源码和环境指纹、模型及Processor revision、预测协议、checkpoint指纹。推理只读取RGB、ID/路径与固定指令，目标和含答案metadata只供监督及离线评价。Food500源转换脚本的上游历史不明，部分早期映射账本、近重复清单和独立审计附件未恢复；完整图片、权重、环境也不随本归档交付。因此现存清单和标签统计可复核，但不能仅凭归档完成全量图像重建与逐tensor权重复核。来源：`A/10_Archive_Manifest/MISSING_MATERIALS.md`，`C/*/test.jsonl.protocol.json`、`N/*/run.json`。

## 3. 任务一：自主模型回答“怎样利用图像生成描述”

### 3.1 A与B是两种真正不同的自主结构

两者共享 ImageNet预训练 ResNet18、224×224 RGB、训练词表与贪心解码。训练只增加水平翻转，验证测试使用短边Resize256和CenterCrop224、ImageNet归一化。正式实验冻结骨干且固定BatchNorm状态。来源：`C/{caption-a,caption-b}/run.json.train_config.model`；`A/09_Source_Code/FoodLens/foodlens_engineering/foodlens/{models.py,data.py}`。

**A：整体视觉条件 + GRU。** ResNet网格经全局平均池化得到512维向量，投影成256维z；z既作为单层GRU初始状态，又与256维词嵌入逐步拼接。模型体现简洁的“整图条件持续引导顺序生成”。

**B：网格 + Transformer Encoder/Decoder。** 保留7×7网格，即49个视觉Token，投影至256维并加二维位置编码，经两层视觉Transformer Encoder；两层Decoder使用因果自注意力和视觉交叉注意力生成描述，4头、FFN1024、dropout0.1。它探索空间细节和图文交互是否改善描述。

来源：同 `models.py` 的 `VisualEncoder/CaptionA/CaptionB`，实际维度见两个 `run.json.train_config.model`。A/B同时改变视觉表示与解码器；这是结构路线对照，不能把差异全归因于空间注意力。B-global将B的视觉输入换成单个全局Token，是计划中的控制，但只有GPU smoke，没有正式消融结论。

### 3.2 正式结果说明什么

正式训练共享seed42、BF16、batch16、lr3e-4、冻结骨干、至多30epoch、CIDEr-D选模、patience5和64Token贪心。A实际结束29epoch、最佳Val在24；B结束26、最佳在21。A在12epoch后从worker0改为4，模型/优化器状态保留，但后续增强随机轨迹改变。来源：`C/*/run.json`、`epochs.jsonl`；`C/caption-a/provenance/loader_transition.json`。

| Food500 Test4938 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | 截断数 |
|---|---:|---:|---:|---:|---:|
| Caption A | 0.040045 | 0.104044 | 0.265459 | 0.244736 | 57 |
| Caption B | 0.046410 | 0.112922 | 0.275357 | 0.323298 | 139 |

来源：`C/{caption-a,caption-b}/test_metrics.json` 的 `samples/scores/truncated`；两组 `missing=failed=0`。前三项原始0–1，CIDEr-D为scorer原始x10，无额外乘100。

B在这次冻结测试中四文本指标均高，支持继续研究网格Transformer路线；但截断更多，不是所有行为都更好。单seed、无正式B-global控制、无训练随机性区间，不足以隔离模块因果或宣称普遍优越。`validation.json`存的是末轮，最佳Val必须读 `epochs.jsonl.selection`，不能混用。

定性分析也同时保留正反例：colcannon样本中B比A更接近土豆/羽衣甘蓝/黄油GT；Bún riêu样本则A较好、B错成另一菜名并重复tomato；另有语义更接近GT的crab描述却CIDEr较低的案例。这表明总体词面指标、局部成功和食材语义并不完全一致。来源：`reports/qualitative_analysis_2026-11-26/task1_cases.csv` 的ID `food500_test_6807c5ff2e46b693a9e9ba75`、`food500_test_600d49c80c672791cd187e7c`、`food500_test_0d28d9f2deba9e2ef41c99fc`；本轮已与 `C/*/test.jsonl` 和manifest核对。案例为目的抽样，不能估总体成功率。

## 4. 任务二：把“描述”改造成可评价的膳食记录

### 4.1 从Legacy GRU到Hybrid V2

原方案以词级GRU生成食材名，以SEP边界对齐重量，并设计A0/A1/A2迁移。早期审查推动了完整类别名、重量对齐和训练集统计的落实；正式实现转向类别级Transformer。LegacyHybrid仅保留兼容与历史测试，未找到其独立正式收敛/Test成绩。来源：`docs/report/proposal/sections/technical_plan.tex`，`docs/reviews/HYBRID_INGREDIENT_WEIGHT_REVIEW_20261123.md`；`A/09_Source_Code/FoodLens/foodlens_engineering/HYBRID_V2.md`。

Hybrid V2复用ResNet18网格和全局特征，但没有B的视觉Transformer Encoder；49个投影/二维位置Token直接供两层类别Decoder交叉注意力。151个完整食材名按固定顺序作为类别Token自回归生成；消费类别后的状态结合全局条件回归对应重量，另有五维整餐MLP。联合优化类别CE、单项重量和整餐标准化SmoothL1。EOS/递增ID约束避免重复类别，程序确定性组装JSON。来源：`N/hybrid-transfer/run.json` 和归档 `models.py` 的 `Hybrid/transfer_visual_backbone`。

这条设计把语言表达问题压缩为“哪些已知食材类别、各多少克、整餐多少营养”，优点是结构可控、误差可分解；限制是训练类别闭集和独立数值头未必能辨别视觉不可见的用油、配方或质量。100% Schema合法来自受约束生成和程序组装，不能与Qwen的自由JSON生成等同解释。

### 4.2 “Transfer”目前证明的是适配入口，不是正迁移

正式 `hybrid-transfer` 只复制Caption A的 `visual.features`，不复制视觉投影、GRU、嵌入或输出头，`copied_tokens=0`。A和Hybrid的ResNet骨干均冻结，未配置layer4解冻，且BatchNorm保持eval。依保存配置与源码推断，所复制骨干在Caption训练中未发生学习变化，不能当作已迁移Caption学到的特征。归档未含权重，不能把代码推断冒充逐tensor比对。来源：`N/hybrid-transfer/run.json.transfer/train_config`；`C/caption-a/run.json.train_config`；归档 `models.py.VisualEncoder`。

同时缺少正式无迁移、同ImageNet初始化及解冻对照，无法估计迁移收益。推荐表述为“完成Caption框架向结构化预测的适配和视觉权重加载”；“任务一知识改善了任务二”当前**未获支持**。

### 4.3 与Original和LoRA的历史Test对照

M0是Qwen3-VL-4B-Instruct；L0是P0训练的Existing LoRA。两者固定同一model/Processor revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`。L0用BF16非量化LoRA，语言attention Q/K/V/O共144模块、5898240训练参数，r8/alpha16/dropout0.05，训练3epoch/441步，batch1×累积16；这不是QLoRA。来源：`N/qwen-lora/trainer/run.json.protocol.qwen_config/scope`、`best.json`。

| Nutrition Test506 | 食材Micro-F1 | 逐图Macro-F1 | 总重量MAE g | 热量MAE kcal | JSON/Schema合法率 |
|---|---:|---:|---:|---:|---:|
| Hybrid V2 visual transfer | 0.390922 | 0.518182 | 60.0911 | 92.4443 | 1 / 1 |
| M0 / P0 | 0.118460 | 0.068857 | 172.1225 | 221.2852 | 1 / 1 |
| L0 / P0 | 0.567784 | 0.661217 | 49.2391 | 88.6496 | 1 / 1 |

来源：`N/hybrid-transfer/test_metrics.json`、`N/qwen-pair/original_metrics.json`、`N/qwen-lora/test_metrics.json`，键 `name_micro_f1/name_macro_f1/totals/json_valid_rate/schema_valid_rate`。Macro是**逐图片F1平均**，不是类别宏平均；全表同506张、没有截断。完整课程要求的五项MSE、单食材Matched/Union误差和四文本指标见02，不能仅以此总览的MAE替代MSE交付。

本次结果中L0识别与数值误差点估计均较好，但识别的大增益未转换为同量级热量改善；单图仍可能食材全对而营养误差较大，Hybrid也有L0失败而自身正确的案例。来源：`reports/qualitative_analysis_2026-11-26/{task2_cases.csv,task2_error_analysis.csv}`。无多seed或这组Test差值置信区间，不能宣称架构优势已普遍成立。`qwen-pair/finetuned.jsonl`与 `qwen-lora/test.jsonl` 是同一预测，不算第二次独立确认。

## 5. 基线可信度研究：Prompt能修复什么，LoRA又学到了什么

### 5.1 从异常到诊断假设

历史M0/P0的506张Test中428张生成 `items=[]` 且五项整餐全零，仍100%合法JSON/Schema。原始raw与token表明模型确实生成空内容，不是解析器吞掉答案。来源：`N/qwen-pair/original.jsonl`，`reports/experiment_audit_2026-11-29/original_qwen_statistics.json`。因此仅报合法率或JSON文本重合会高估任务完成。

诊断按“工程错误、视觉失效、结构化指令触发行为”逐一检验：E1在有意选择的12个历史Test样本上复现9空3非空及token；E2自然语言12个均非空，说明基本视觉响应仍在；E3一般结构化改写全部为空；E3b组合约束12个均合法非空；E4固定E3b换图6次，输出主体跟随替换图。来源：`E/final_conclusion.md`、`E/experiment_comparison.csv`，前序 `P/external_reports/gpu_validation_2026-11-29/`。

这些支持受测任务条件下的生成退化和视觉输入影响，不证明每张图识别正确，也没有识别内部神经机制。E3c/E5/E6没有执行；诊断12例来自Test、经过挑选，不能当独立总体成绩。组合Prompt同时改变多句，也不能把成因唯一归于“禁止空”一句。

### 5.2 Prompt探索保留了失败和代价

P1在P0上增加完成要求与严格视觉约束，414 Val中M0 Micro-F1从11.302%降至3.755%，空率升高；这是失败候选。P2保留完成要求、减少因不确定而空的倾向；P3放宽名称粒度；P4沿用E3b整体指令。48张开发筛选中P4虽无空输出，却17条Schema失败，不能称全部成功。P2按预定空率/F1/合法率/重量与热量门槛获选，随后扩至414；其余366仍属同一Val。来源：`S1/comparison414.csv`；`S2/{comparison48.csv,selection_rules.json,REPORT.md}`、`S2/expansion/comparison414_and366.csv`。

P2确实改善M0，但伴随Precision下降、碳水MAE变差、仍有合法空输出。研究价值是将“是否完成”“食材精确名”“重量营养”“结构合法”分开验证，而非只挑最好Prompt分数。

### 5.3 最终六组Validation矩阵与结论

L1是从同一M0重新以P2训练的New LoRA，不是继续训练L0。新旧训练共享数据、种子、步数、优化器和LoRA范围；训练内生成选模均固定P0。Trainer BF16包装与独立推理上下文不同，训练内分数不能直接复用为独立矩阵，因此E组实际另行推理。来源：`S4/{REPORT.md,epoch_comparison.csv,E_reuse_check.json,selection.json}`。

| 同一414张Validation | P0推理Micro-F1 | P2推理Micro-F1 | 解释 |
|---|---:|---:|---|
| M0 原始模型 | 11.302% | 23.988% | Prompt解除部分退化，仍落后于微调 |
| L0 P0训练 | 50.389% | 49.849% | P2未带来稳定额外收益 |
| L1 P2训练 | 50.493% | 50.895% | 最高点估计为开发候选，额外收益有限 |

来源：`S4/comparison414.csv.name_micro_f1`，`matrix414/{A,B,C,D,E,F}/metrics.json`。六组均414且ID相同；不是Test成绩。

10000次图片级配对Bootstrap显示：M0的P2−P0为+12.686pp，95%CI[10.398,15.096]；固定P2，L0−M0仍+25.861pp，[22.933,28.787]，五项整餐MAE均改善；L1/P2相对旧L0/P0仅+0.507pp，[-1.127,2.131]。来源：`S4/bootstrap/paired_bootstrap.csv` 的 `contrast/metric/estimate/ci95_low/ci95_high`，F1原单位0–1转为百分点。图片配对CI不涵盖训练随机性、Prompt筛选和选模不确定性，无多重比较校正。

因此，在该开发Validation范围内，“原始差分完全只是Prompt问题”不成立；Prompt修正不能替代任务微调。训练Prompt影响部分召回/数值趋势，但主Micro额外增益未确证；新旧LoRA都未显示强烈的P0/P2依赖证据，跨零区间也不证明等价或对任意Prompt稳健。不能把任务适配收益全归因于更会看图，其内在来源尚未分解。

### 5.4 历史Test存在，但新的六组Test尚未齐备

截至本分析，Stage5完成冻结、复用审计和工程准备；M0/P0、L0/P0可复用历史506条，其余四组仍缺2024条新预测。不能抹去已有历史Test，也不能用六组414 Val冒充新Test。后续诊断/Prompt开发已接触12个Test样本；排除已知暴露后的494子集只作敏感性分析，不能宣称绝对未接触。来源：`S5/{preparation_status.json,prepared/reuse_audit.json}`，`A/09_Source_Code/FoodLens/foodlens_engineering/STAGE5_TEST_PREPARATION.md`。

## 6. 工程成果、补充研究与未完成课程内容

工程链路已从Windows CPU合成验证推进到Linux/RTX5090真实权重训练、保存恢复、生成、四指标和Java METEOR调用。首次确定性CUDA CE与eval cuDNN GRU反传失败均被保留、修复并回归；这些证明实施可运行，不是精度提升机制。来源：`X/deploy-20261125-1215/REPORT.md` §1–6。

数据加载与并发有真实短测：worker优化3.05×，A/B共享GPU总吞吐1.89×；CPU tiny生成缓存A/B/B-global分别5.72×/2.19×/2.12×，正式A/B缓存关闭，GPU缓存收益未测。Prompt推理batch2未通过token/JSON一致性门禁，正式使用单图接口加并发。来源：`X/required-20261125-loader4/ACCELERATED_HANDOFF.md`；`foodlens_engineering/CAPTION_CACHE_FIXES.md`；`S2/REPORT.md`性能章节。设备、长度和短测范围限制很强，适合答辩备用，不能当总体模型质量成果。

SCST已实现真实CIDEr奖励与反传，完成GPU小批4次更新；缺正式收敛和同起点等步数CE对照。Judge与人评工具存在，未有正式评分、人工一致性或相关性结果。B-global正式消融、多seed、独立增强/超参网格、额外预训练模型对比未找到实际结果。知识编辑启发的多维评价尚未开展，只是后续研究方向。来源：`A/PROJECT_STATUS.md`，`X/deploy-20261125-1215/REPORT.md`，`A/EXPERIMENT_INDEX.md` EXP-063至075。

## 7. 研究成果与计划的对应地图

| 研究问题/交付 | 当前实际进度 | 能支持的表述 | 缺少什么 |
|---|---|---|---|
| 两种自主Caption结构 | A/B正式训练、全量Test | 完成结构实现与同协议比较 | 多seed、正式空间单因素消融 |
| 可信图文/结构数据 | 冻结清单、原划分、审计和哈希 | 可追溯身份与全样本评价基础 | 部分旧原始审计附件、近重复裁定 |
| 结构化自主模型 | V2训练、Test506、三类损失与程序组装 | 完成类别/重量/整餐预测原型 | 闭集限制、数值长尾误差 |
| 任务一迁移 | 只加载冻结CNN的visual迁移入口 | 完成模型适配和加载 | 无迁移控制、真正任务学习表征迁移 |
| 多模态领域适配 | L0/P0历史Test；L1训练与六组Val | 同条件下微调有较好点估计；有效P2后仍有收益 | 新六组Test、训练随机性 |
| Prompt诊断 | E1/E2/E3/E3b/E4、P0–P4与配对交互 | 结构有效不等于内容正确；指令与微调有不同收益 | 独立确认、逐句机制分解 |
| SCST | 核心实现和GPU小批反传 | 技术链路已打通 | 正式SCST/等步CE及质量比较 |
| Judge/人工评价 | 工具、导出和协议入口 | 已具实施基础 | 正式评分、一致性分析 |
| 性能优化 | CPU缓存、GPU加载与并发短测 | 有条件的工程吞吐改善 | 正式checkpoint真实生成GPU缓存基准 |
| 知识编辑启发多维评价 | 尚未正式开展 | 后续研究假设 | 明确问题、对照和实测 |

来源：前述 `C/N/S1–S5` 原始结果与 `A/PROJECT_STATUS.md`、`A/EXPERIMENT_INDEX.md`。每项“完成”限定于表内范围，代码存在、smoke通过和研究结论成立分别判断。

## 8. 当前评价与复现边界

评价以稳定ID对齐全样本，缺失、解析失败和截断留在分母。食材名做既定NFKC/小写/空白规范化，同名重量合并，不额外借测试标签加同义词；Macro-F1是逐图平均。Matched重量只看命中食材，Union口径保留漏检/多检，不能单看Matched夸大端到端重量精度。不可解析/缺失记录按空食材与零总量；可解析但Schema失败者保留可读有限非负字段，其余按既有规则处理。来源：`A/09_Source_Code/FoodLens/foodlens_engineering/foodlens/{metrics.py,caption_metrics.py}`。

任务二四文本指标基于完整规范化JSON，公共字段和格式贡献重合；不能与Caption自然语言分数跨任务排名。实际离线CIDEr-D的DF来自**本次评价参考语料**，SCST奖励才使用固定Train-only缓存；与方案中部分“任务二DF训练冻结”文字不同，应以实际协议披露。BLEU-4/METEOR/ROUGE-L为原始0–1，CIDEr-D为原始x10。来源：`C/*/test_metrics.json.protocol`、`N/*/test_metrics.json.text.protocol`、归档 `caption_metrics.py`。

六组独立Val矩阵主要有结构/F1/MAE/MSE，没有发现完整六组四文本指标结果；训练内每epoch文本指标不能代替独立矩阵。权重/完整图片缺省、Trainer与独立推理数值上下文、历史来源附件缺失和Test诊断暴露均应随结论说明，详见05。现有证据能够支撑中期的设计、原型、对照与问题分析，不能据此宣称所有结题实验已经完成。

后续顺序宜先冻结六组Test协议并完成确认与暴露敏感性分析，再补真正可检验的迁移/结构对照、正式SCST与CE、Judge/人评和训练随机性。已有Test不继续用于调Prompt；新的结论由独立冻结条件产生。中期主线应始终围绕“自主视觉描述→结构化适配→与预训练微调比较→对失效模型行为进行验证”，Prompt研究作为基线可信度和研究方法的展示，不替代两项必选任务。


归档说明：本文中的 `reports/` 证据路径保留原实验定位；完整归档不随 Git 提交。已提交的精简证据、来源哈希及领取说明见[实验依据](../experiments/midterm-20261202/README.md)。
