# FoodLens 中期汇报图表规划

分析截止：2026-12-02（北京时间）。本文规划素材与数据加工，不生成研究图、模型新预测或最终PPT。图表编号与[汇报策划](03_MIDTERM_PRESENTATION_STRATEGY.md)一致；每个编号是内容单元，允许合并、拆分或移入附录，编号数量不代表最终页数。

## 1. 选图原则与来源路径

核心视觉顺序为“任务与可信数据 → 自主A/B → 自主Hybrid V2 → 历史Test对照 → Prompt行为诊断 → 证据与计划”。A/B、Hybrid设计和既有正式结果占主体。Prompt研究正文优先保留F10–F12中的精简组合，其余转为可选或答辩备用，不因最近研究产物丰富而压缩自主模型。

以下缩写均从**仓库根**展开；Markdown链接则从当前`docs/midterm/`展开。表内`{a,b}`或`{A..F}`是多个实际文件的书写约定，不是文件名。

| 缩写 | 仓库根相对路径及入口 |
|---|---|
| A | [FoodLens_Midterm_Archive_20261202/FoodLens_Midterm_Archive](../experiments/midterm-20261202/README.md) |
| C | `A/03_Task1_Image_Captioning/artifacts/required-20261125-accelerated`；[Caption A指标](../experiments/midterm-20261202/README.md)、[Caption B指标](../experiments/midterm-20261202/README.md) |
| N | `A/04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated`；[Hybrid指标](../experiments/midterm-20261202/README.md)、[Original指标](../experiments/midterm-20261202/README.md)、[L0指标](../experiments/midterm-20261202/README.md) |
| P | `A/05_Prompt_LoRA_Experiments` |
| E | `P/external_reports/final_qwen_diagnosis_2026-11-29`；[最终诊断](../experiments/midterm-20261202/README.md) |
| S2 | `P/artifacts/prompt-diagnostics-round2/run-20261201T162853Z`；[Prompt筛选数据](../experiments/midterm-20261202/README.md) |
| S3 | `P/artifacts/prompt-lora-stage3/run-20261201T170209Z` |
| S4 | `P/artifacts/prompt-lora-stage4/run-20261201T173528Z`；[六组数据](../experiments/midterm-20261202/README.md)、[配对区间](../experiments/midterm-20261202/README.md) |
| K | `A/09_Source_Code/FoodLens/foodlens_engineering`；[实际模型代码](../experiments/midterm-20261202/README.md)、[Hybrid V2说明](../experiments/midterm-20261202/README.md) |
| Q | [reports/qualitative_analysis_2026-11-26](../experiments/midterm-20261202/README.md)，是当前本地另有案例包；不应误称归档`08_Visualizations/`新生成的实验图 |
| G | [docs/report/proposal/figures/architecture](../report/proposal/figures/architecture/README.md)，开题已有PDF/PNG/SVG/drawio及场景源 |

## 2. 已有素材审查与复用决定

审查以现有SVG标签、对应可编辑源、实际模型代码和正式run配置为依据。“文件存在”与“可不加核对直接代表当前实验”分开处理。[归档可视化索引](../experiments/midterm-20261202/README.md)主要是链接清单，不是已经完成的中期结果图集。

| 现成素材 | 可以保留什么 | 展示前必须处理什么 | 决定 |
|---|---|---|---|
| [figure07_caption.svg](../report/proposal/figures/architecture/figure07_caption.svg)及同名前缀PDF/PNG/drawio | 全局视觉+GRU、网格Encoder/Decoder、初始状态及每步视觉条件、因果/PAD mask；适合F03 | 补本次ResNet18冻结、2层/4头/256维与实际词表；图示省略残差/LayerNorm要保留说明；缓存开关不需进入主图 | 主干可复用；按当前run加图注后使用，不需从零绘制 |
| [figure06_system.svg](../report/proposal/figures/architecture/figure06_system.svg) | 两任务共享数据/评价、选做方向的总体关系 | 原图写“Transfer A: visual + GRU”和“LoRA/QLoRA”，与正式V2/非量化LoRA不符；Judge-human agreement尚未实测 | 必须改绘成当前状态图F01，完成与计划用实/虚线区分 |
| [figure08_hybrid.svg](../report/proposal/figures/architecture/figure08_hybrid.svg) | 仅可作Legacy历史方案备份 | 图为GRU、词级SEP、复制投影/GRU/词表，与当前类别级Transformer V2实质不同 | **不能用于当前Hybrid；F06必须重画**，禁止仅改标题冒充V2 |
| [figure09_qwen.svg](../report/proposal/figures/architecture/figure09_qwen.svg) | 冻结基座、语言注意力Q/K/V/O LoRA、assistant-only监督和配对评价关系 | 删去或醒目标“未执行”的Optional QLoRA/NF4；当前BF16、quantization=none；基座细节不能把抽象mapper当作新增训练模块 | 修订后作F08侧栏或可选小图，不能用QLoRA文献图代替实测配置 |
| [S4/loss_curves.png](../experiments/midterm-20261202/README.md) | 真实L0/L1 Trainer日志曲线，可用于F13 | L0输入P0、L1输入P2，loss不可直接作模型优劣比较；不要误用`S4/selftest/loss_curves.png`夹具 | 可直接使用并加清晰条件图注；推荐与每epoch选模点分面 |
| [E/evidence/visual_review.jpg](../experiments/midterm-20261202/README.md) | 固定诊断12例接触表，图像素材可核对 | Test有意选样，含LoRA优秀例；不是随机代表性样本；不把12/12转非空称总体性能 | 接触表可直接作备用；正文只裁出必要案例并重新排版 |
| Q的`images/`、`task1_cases.csv`、`task2_cases.csv` | 已有真实图像、GT与多模型输出，适合F05/F14 | CSV按ID回连归档原始预测和指标；目的抽样不能估总体成功率；不缩写数值却保留不存在的精度 | 原图可直接用；比较卡片需重排，当前不是成品汇报图 |

不存在可直接拿来证明正式B-global、SCST收益、Judge一致性、完整六组新Test的结果图。相关架构/代码/烟测截图若展示，必须明确“原型/计划”，不能借标题变成研究结果。

## 3. 核心与可选图 F01–F08：项目、自主模型及历史Test

### F01 一张RGB餐照到两类输出：任务关系与完成状态（核心）

- **问题与形式：** 为什么任务一和任务二是同一项目？用左右分支任务图；无数值横纵轴。节点为RGB、Caption A/B、Hybrid V2、Original/L0、Caption/JSON、对应评价；选做SCST/Judge放边栏。
- **来源与字段：** [课程要求](../COURSE_REQUIREMENTS.md)第二至四节；`K/foodlens/models.py`的`CaptionA/CaptionB/Hybrid`，`N/hybrid-transfer/run.json.transfer`，`N/qwen-lora/trainer/run.json.protocol.qwen_config`；`A/PROJECT_STATUS.md`的实际进度。
- **期望结论与限制：** 共同视觉输入、不同输出/监督/评价；自主模型是主体，预训练模型是对照。不要画成Caption文本被直接送进Hybrid的级联；只画真实的视觉权重加载箭头，并标“收益待对照”。
- **现成与加工：** `G/figure06_system`有旧图，但须按第2节重绘。展示JSON若为人工说明，标“Schema示意”；真实输出则注明样本ID和split。

### F02 冻结数据与可信比较：数据流及分布（核心主图，可选分布面板）

- **问题与形式：** 数据规模变化是丢数据还是去冲突？主图用带计数的数据流；旁表标Train/Val/Test的caption数/图片数。可选面板：Nutrition食材数直方图，横轴每图食材数，纵轴各split内百分比；另面板总重量g的分位数/ECDF，不共轴混单位。
- **来源与字段：** [Food500最终审计](../reviews/FOOD500_MANIFEST_FINAL_20261124.md)§3–7；`A/02_Datasets/FoodLens/data/caption_manifest.jsonl`的`split/sha256/duplicate_group`及`caption_data_lock.json.manifest_sha256`；`A/02_Datasets/FoodLens/data/annotations/{train,val,test}.jsonl`的`target.items / target.total_weight_g`；[数据验收](../reviews/DATA_MANIFEST_ACCEPTANCE_20261124.md)§3。
- **读数与限制：** 官方24820条=派生24689+126跨划分冲突Train+5缺图；派生17758/1993/4938条caption，Nutrition为2338/414/506。Nutrition单食材比例与未见类有split差异，不能以Val/Test分数差判断进退。近重复dHash候选尚未完整人工裁定，不标“彻底无泄漏”。
- **现成与加工：** 没有同口径成品图，需从既有JSONL离线统计绘制；报告中的缺失历史图像审计附件不得伪造为已恢复。分布不是新增模型实验。

### F03 自主Caption A/B并列架构（核心）

- **问题与形式：** 两种新实现结构如何生成caption？左侧A：ResNet18→GAP→投影z256；z同时初始化GRU并拼入每步词输入。右侧B：7×7网格→49token/256维+二维位置→2层Encoder→2层因果Decoder、4头→词表4210。用实线区分训练teacher forcing与虚线自回归反馈。
- **来源与字段：** `K/foodlens/models.py`的`VisualEncoder/CaptionA/CaptionB`；`C/caption-{a,b}/run.json 的 train_config.model/vocab/train_config`；图源`G/figure07_caption.{svg,drawio}`。
- **期望结论与限制：** A是全局条件循环，B保留空间并建模交互；是两条整体架构比较，不能用该图把结果归因于单一注意力或空间因素。B-global只是待完成正式消融，不在B结果旁附一个虚构分数。
- **现成与加工：** 可复用旧图主结构并补run图注。冻结ResNet用锁图标，避免让观众误以为全骨干端到端更新；不需在主图塞缓存优化细节。

### F04 Caption训练曲线与选模点（可选；T03为核心）

- **问题与轴：** 为什么不按最后epoch或最低loss选模型？横轴epoch，左面板纵轴Validation CIDEr-D原scorer单位，右面板纵轴teacher-forced `val_loss`；A/B颜色固定，绝不把不同单位共用同一纵轴。
- **来源与字段：** `C/caption-{a,b}/epochs.jsonl`的`epoch/selection/improved/val_loss`；`C/caption-a/provenance/loader_transition.json`及`A/06_Other_Experiments/experiments/required-20261125-loader4/loader-transition.json`。
- **期望结论与限制：** 标A best24/stop29、B best21/stop26；A在epoch12→13画loader变更竖线，说明保留模型/优化器但augmentation RNG轨迹改变。曲线支持本次生成选模与loss最小点不同，不证明普遍过拟合机制。
- **现成与加工：** 需重绘。根`validation.json`是末轮，不能拿来标best；T03四项Test表才是主要效果证据，曲线不替代Test。

### F05 Caption成功与失败同图对照（核心至少一正一反）

- **问题与形式：** 平均指标优势体现在哪些内容，哪些错误仍存在？图卡无坐标轴，列为原图、GT、A、B，附样本ID、Test、抽样方式和单样本指标；长度允许时逐字保留，裁短则加省略号并链接全文。
- **来源与字段：** [task1_cases.csv](../experiments/midterm-20261202/README.md)的`sample_id/selection/ground_truth/caption_a/caption_b/caption-a_CIDEr-D/caption-b_CIDEr-D`；原始`C/caption-{a,b}/test.jsonl`、`test_metrics.json.per_sample`与Food500 manifest按ID复核；图片`Q/images/<id>.jpg`。
- **推荐样本与限制：** `food500_test_6807c5ff2e46b693a9e9ba75`为B更贴近GT的colcannon；`food500_test_600d49c80c672791cd187e7c`为B错菜名并重复、A更好的反例；备用`food500_test_0d28d9f2deba9e2ef41c99fc`说明词面指标与食材语义可能不一致。目的选样不代表总体比例，单图CIDEr不能当模型平均值。
- **现成与加工：** 图片/文本已有，比较卡需重新排版；突出相对GT的词句，不未经看图把所有差异判成人工确认的视觉幻觉。

### F06 Hybrid V2类别与数值联合预测架构（核心，必须重画）

- **问题与形式：** Caption怎样适配为食材、单项重量和整餐营养？无坐标轴，画RGB→冻结ResNet18→49视觉token→投影256+二维位置→2层类别Transformer Decoder；**这里没有视觉Transformer Encoder**。另一支GAP v512→z256，食材重量头用已消费类别的`h_j`与z，整餐头用v与z输出五维；结果由程序组装JSON。
- **来源与字段：** [HYBRID_V2.md](../experiments/midterm-20261202/README.md)“架构与监督”；`K/foodlens/models.py`的`Hybrid`；`N/hybrid-transfer/run.json 的 train_config.model/ingredient_vocabulary/train_config`。
- **期望结论与限制：** 151真实食材类+4特殊符号=155词表项；分类CE和Train统计标准化SmoothL1为联合学习。细节插图标`h_(j−1)→c_j`、`h_j+z→w_j`，避免把重量错对齐到预测下一类的状态。整餐五维不是食材重量求和，原GT本来不完全相等。JSON合法来自确定性组装，不能说学会语言格式生成。
- **现成与加工：** `G/figure08_hybrid`为词级GRU/SEP旧方案，不能复用；需按代码新绘可编辑图。主图省略每层实现参数，4头/FFN1024/Softplus放图注或备用。

### F07 参数迁移范围与待验证收益（核心可并入F06）

- **问题与形式：** 到底迁移了什么，是否证明正迁移？用源A/目标V2模块对齐图，实色箭头仅连`visual.features`，投影、GRU、embedding、词表和新头标“未复制”；不用数值效果柱，因为没有无迁移正式对照。
- **来源与字段：** `N/hybrid-transfer/run.json.transfer.mode/modules/copied_tokens`；`C/caption-a/run.json.train_config.model.frozen_backbone/train_config.unfreeze_layer4_epoch`；`K/foodlens/models.py`的`transfer_visual_backbone`和冻结逻辑；正式运行快照`reports/experiment_audit_2026-11-29/source_files/snapshot/{caption-a,hybrid-transfer}/foodlens/models.py`。
- **期望结论与限制：** 实际只复制视觉骨干，源A训练中该骨干冻结。按代码/配置推断，迁移参数没有经历Caption适配；权重未归档，不能把逐tensor相同说成已本轮验证。完成适配入口≠测得迁移收益。后续scratch/同ImageNet初始化、有效变化源表征对照列T11。
- **现成与加工：** 无当前可用图；旧figure06/08的“复制GRU/投影/词表”箭头必须移除，重新绘制小模块图。

### F08 历史506 Test：三条路线的能力分解（核心）

- **问题与轴：** 自主结构化模型与预训练适配各改善什么？面板a横轴Hybrid V2、Original/P0、L0/P0，纵轴Micro-F1 %；面板b–f横轴同模型、纵轴各项MAE，重量/蛋白/脂肪/碳水g、热量kcal分面。MSE以T05呈现，不与MAE共轴。结构合法率及空记录作为紧凑侧表。
- **来源与字段：** N三个指标入口的`name_micro_f1/name_macro_f1/json_valid_rate/schema_valid_rate/totals.<field>.mae/mse/count`；`N/qwen-pair/original.jsonl`的`raw/eos`核验428/506空零；实际LoRA配置来自`N/qwen-lora/trainer/run.json.scope/protocol.qwen_config`。
- **期望结论与限制：** Micro-F1为39.09/11.85/56.78%；L0本次五项MAE/MSE点估计均低于Hybrid，热量MAE差仅约3.79kcal，不夸成营养估计已解决；三者Schema均100%而Original84.58%为空零。单seed、历史Test无配对显著性区间，不自行加误差棒或显著星号。
- **现成与加工：** 需依据指标新绘。可加修订后的Qwen小图：BF16、无量化、语言注意力Q/K/V/O LoRA，r8/alpha16；不标QLoRA/NF4。任务二完整JSON文本分数见T06，与任务一自然Caption不横向比较。

## 4. 补充研究与案例图 F09–F14

### F09 空记录诊断链与RGB替换控制（核心可压缩；详细矩阵备用）

- **问题与形式：** 原始Qwen是否根本看不到图？用“历史现象→排查工程假设→小样本行为干预”流程图，不按日期堆日志。主节点标E1复现9/12空、E2自然语言12/12非空、E3结构化12/12空、E3b12/12合法非空；E4六对用“固定Prompt、替换RGB→主体随图”配对箭头。
- **来源与字段：** `E/experiment_comparison.csv`的`experiment/sample_id/image_source_id/items_count/all_five_zero/json_valid/schema_valid/eos/truncated`；`E/evidence/E4_paired_analysis.json`、`input_pair_audit.json`；[诊断结论](../experiments/midterm-20261202/README.md)“E4的因果对照”。
- **期望结论与限制：** 支持受测Prompt条件下的生成退化和基本RGB响应，排除“必然无法生成完整Schema”的解释；不证明内部层级根因、全面视觉能力或营养准确。12例有意选自Test，不估总体准确率。E3c/E5/E6未执行，不画实测节点；汇总66行也不是本轮新增调用数。
- **现成与加工：** 接触表已有，研究流程和换图卡需重画。用`E/evidence/images/`与E4记录中的实际替换图ID，不错配GT到原图。

### F10 Prompt改变了输出状态，但非空不等于成功（核心或与F11合并）

- **问题与轴：** P2修正解决了多少任务完成问题？用100%堆叠条，横轴M0/P0、M0/P2、L0/P0、L0/P2（或完整六组），纵轴全414样本比例；三色为Schema合法空、合法非空、无效，直接标计数。
- **来源与字段：** `S4/comparison414.csv`的`group/model/inference_prompt/samples/valid_empty/valid_nonempty/invalid/schema_valid_rate/empty_record_rate`；M0/P0为327/87/0，M0/P2为107/294/13。P0→P2的逐ID状态转移可由`S4/sample_diagnostics.jsonl`与S3已有转移分析复核。
- **期望结论与限制：** 空率降低同时产生格式失败；M0/P2仍107空，未解决全部问题。不能用`1−empty_record_rate`当成功率。P2在Original上的Precision下降和碳水MAE增加须与T08或F12同时披露。
- **现成与加工：** 无成品，重绘；P4的0合法空若加为48张小插图，必须同时显示17/48无效，不能混进414横轴不注明分母。

### F11 冻结Prompt下LoRA仍有收益：模型×Prompt交互（核心）

- **问题与轴：** Prompt优化能否替代任务适配？横轴推理P0/P2，纵轴414 Validation Micro-F1 %；M0、L0用两条线，L1为可选第三条虚线。横轴为离散条件，连线仅强调配对比较，不暗示连续响应函数。
- **来源与字段：** `S4/comparison414.csv.name_micro_f1`；M0 11.302→23.988，L0 50.389→49.849，L1 50.493→50.895。S3交互源`S3/bootstrap/paired_bootstrap.csv`的`contrast=(D-C)-(B-A)`；L1训练Prompt交互用S4的`(F-E)-(D-C)`。
- **期望结论与限制：** Original有明显Prompt收益，已有LoRA上不再重复，组合仍明显优于Original/P2；M0/L0交互−13.225pp为外部性能非加性，不能当内部知识或权重机制证据。L1不是正式Test最优模型；CI不要从不同模型单独区间相减，关键差值给F12。
- **现成与加工：** 无成品，重绘；角标必须写“Validation414，含Prompt开发48；seed42”。不要把Stage1的P1矩阵字母B/D套到此处P2矩阵。

### F12 配对差值森林图：收益、代价与不确定性（核心精简版；全指标备用）

- **问题与轴：** 哪些差异有足够图片样本证据？横轴配对差值，竖直零线；纵轴比较名。正文选择Micro-F1三行：B−A、D−B、F−C或F−D；可选Precision和碳水MAE代价面板，各单位独立。点和横线为estimate与95%percentile CI。
- **来源与字段：** `S4/bootstrap/paired_bootstrap.csv`的`contrast/metric/estimate/ci95_low/ci95_high`。Micro：B−A +12.686 [10.398,15.096]pp；D−B +25.861 [22.933,28.787]pp；F−C +0.507 [−1.127,2.131]pp；F−D +1.046 [−0.573,2.696]pp。不利面板：B−A Precision−9.930 [−15.999,−4.185]pp，碳水MAE+2.383 [0.478,4.285]g。
- **期望结论与限制：** 有效Prompt下LoRA收益仍在；P2重新训练的主要Micro优胜尚未确认；跨零不能证明等价。10000次、seed42、图片ID共享重采样、含重复ID、无多重校正，仅图片不确定性；不涵盖训练随机性/筛选/选模。
- **现成与加工：** 需重绘。F1数据0–1转百分点乘100一次；误差改善在MAE轴负向，而F1改善为正向，图注说明方向，不通过反转符号掩盖代价。

### F13 L0/L1训练过程与选模（可选，答辩备用）

- **问题与轴：** 训练Prompt改变后如何保证监督和选模可比？面板a横轴step/epoch、纵轴各自teacher-forced loss；面板b横轴epoch、纵轴固定P0生成的Validation Micro-F1，标step147/294/441和best441。训练配置差异作为旁栏，不用loss排序。
- **来源与字段：** `S4/loss_history.csv`、`epoch_comparison.csv`的`epoch/step/L0_loss_P0/L1_loss_P2/L0_ValidationP0_micro_f1/L1_ValidationP0_micro_f1`；`S4/selection.json`、`sequence_audit.json`、`E_reuse_check.json`。
- **期望结论与限制：** 两者同seed42/3epoch/441更新，独立从M0初始化，仅训练Prompt干预；P0生成选模保持一致。L0与L1 loss的输入条件不同，不直接解释高低。训练内BF16包装与独立PEFT forward不同，训练内0.508910不是独立E组0.504933，不能混用。
- **现成与加工：** 真实`S4/loss_curves.png`可直接复用并补图注；要展示选模需从CSV新增面板。`S4/selftest/`是夹具，禁止采用。

### F14 任务二同图三模型：识别、重量、营养分开看（核心一组；更多备用）

- **问题与形式：** LoRA平均领先是否意味着每例都好？图卡列原图、GT、Hybrid、Original、L0；上部食材及重量，下部五维总量或选择最有解释力的字段；固定同一单位，单图误差标“绝对误差”，不叫MAE。
- **来源与字段：** [task2_cases.csv](../experiments/midterm-20261202/README.md)的`sample_id/selection/ground_truth/Hybrid Transfer_parsed/Original Qwen_parsed/Qwen LoRA_parsed`；[错误分解CSV](../experiments/midterm-20261202/README.md)的`model/tp/fp/fn/f1/field/gt/prediction/absolute_error`；`N/{hybrid-transfer,qwen-lora}/test.jsonl`和`N/qwen-pair/original.jsonl`与原始标注按ID复核；图片Q/images/。
- **推荐案例与限制：** `dish_1556575327`两模型三食材都对但总量仍偏；`dish_1562790775`Hybrid三类全对、L0仅spinach(raw)，展示个例反转；`dish_1558375886`三类认对但GT1050.5kcal，Hybrid376.7、L0700，展示长尾营养低估。复杂组合备用`dish_1565986733`。这些是目的抽样/少量随机混合，不据20例计算整体胜率；个例脂肪反转不改写L0历史Test五项总体MAE均较低的事实。
- **现成与加工：** 原图和原始文本已有，需新排比较卡；若再放P2成功案例`dish_1566934085`，必须另标Validation，不能插入历史Test三模型卡而不分组。

## 5. 表格 T01–T11：字段、研究用途及制作范围

以下均推荐重新排版为可编辑表；既有JSON/CSV是原始数值来源，不是建议截图的汇报表。完整数值以[02结果与发现](02_EXPERIMENT_RESULTS_AND_FINDINGS.md)为准。正文表只保留能读清的核心字段，其余列放附录，不能删掉不利结果或课程要求的MSE。

| 编号与优先级 | 研究问题／表字段 | 原始来源与字段 | 期望结论、限制及现成状态 |
|---|---|---|---|
| **T01 课程要求与进度（核心）** | 行：任务一、任务二、SCST、Judge、人评、补充Prompt；列：课程性质、实际实现、正式实验、下一验收 | `docs/COURSE_REQUIREMENTS.md`第二至五节；`A/PROJECT_STATUS.md`、`A/EXPERIMENT_INDEX.csv`的任务/状态；`K/STAGE5_TEST_PREPARATION.md` | 两必选有正式结果；选做仅代码/SCST GPU smoke，Judge/人评无结果。现有索引可取材，需重排；不把计划当已完成 |
| **T02 数据与可信度（核心精简，完整备用）** | 行：Food500、Nutrition；列：来源revision、实际Train/Val/Test、输入/标签、冻结依据、已解决问题、未决限制；可加OOV表 | `A/02_Datasets/FoodLens/data/{sources.json,caption_data_lock.json,caption_manifest.jsonl,annotations/*.jsonl}`；`docs/reviews/FOOD500_MANIFEST_FINAL_20261124.md`§3–7及`DATA_MANIFEST_ACCEPTANCE_20261124.md`§3；字段`split/duplicate_group/target.items` | 数据可信度是建模前提；不能把Nutrition原始官方规模等同课程3258。近重复候选/来源派生链和缺失审计附件保留。无成品，重排；哈希只显示短指纹并提供全文链接 |
| **T03 A/B正式Test四指标（核心）** | 行A/B，列Test4938、BLEU-4、METEOR、ROUGE-L、CIDEr-D、截断数/率；脚注best/stop epoch与seed | `C/caption-{a,b}/test_metrics.json.scores/samples/truncated/failed`，`epochs.jsonl.epoch/selection/improved`；`run.json.train_config` | B四项更高但截断139高于A57；A/B不是单因素消融，无多seed。无现成结果表，重排；BLEU/METEOR/ROUGE0–1，CIDEr原scorer x10不额外乘100 |
| **T04 历史Test食材/格式（核心）** | 行Hybrid/OriginalP0/L0P0；列Micro-P/R/F1、逐图Macro-F1、Schema%、合法空数、截断数；备用TP/FP/FN与单项重量matched/union | N三份`test_metrics.json`的`name_micro_* /name_macro_f1/tp/fp/fn/weight_matched/weight_union`；Original原始`raw`；均Test506 | L0本次识别领先；100%Schema掩盖Original428空零。Macro是每图平均非类别平均；matched覆盖不同，不作独立重量能力排名。需重排 |
| **T05 历史Test五项MAE与MSE（核心）** | 行5字段，列三模型各MAE/MSE；分两张紧凑子表或MAE主表+MSE并列表；字段单位g/g²及kcal/kcal² | N三份指标的`totals.{total_weight_g,total_calories_kcal,protein_g,fat_g,carbohydrate_g}.{mae,mse,count}`，count均506 | 课程要求MSE明确覆盖；L0五项点估计均较低但仍大误差；不造“Hybrid脂肪MAE更低”结论。不同物理单位不汇成一个平均MSE，无成品需重排 |
| **T06 任务二完整JSON文本指标（核心紧凑或备用）** | 三模型×BLEU-4/METEOR/ROUGE-L/CIDEr-D；注明完整JSON序列与Test506 | N三指标的`text.scores`、`text.protocol`：`foodlens.complete_json.v1/foodlens.word_v1` | L0词面重合更高；公共键与格式贡献分数，不能与任务一caption分数比较或替代F1/数值。历史METEOR未被后续审计独立重跑的限制保留；需重排 |
| **T07 Prompt筛选与失败（可选）** | P0–P4行，列构成/单因子或组合、Micro/Macro、Schema、合法空/非空/无效、重量/热量/碳水MAE、是否过筛 | `S2/comparison48.csv`相关字段，`S2/prompts.json`、`selection_rules.json`；完整扩展`S2/expansion/comparison414_and366.csv.population` | P2/P3过冻结门槛，P2按Micro优先选；P1恶化，P4虽非空但17/48Schema失败。48筛选和366扩展仍Validation，不当独立确认。CSV可直接加工成表，不截图整份报告 |
| **T08 六组414 Validation与关键配对比较（核心精简，完整备用）** | 行M0/L0/L1×P0/P2；列Micro、P/R、Macro、Schema、空/非空/无效、五MAE；备用五MSE、matched/union；第二小表比较D−B/F−D/F−C及CI | `S4/comparison414.csv`全部相关列；`S4/matrix414/{A..F}/metrics.json.totals/weight_*`；`S4/bootstrap/paired_bootstrap.csv` | 结构/识别/数值都报告；L1最高点估计不等于证实优胜。该独立六组未保存四文本全矩阵，不能把每epoch训练内指标补作六组结果。需重排，分母414，绝不标Test |
| **T09 结论证据等级（核心结尾简版，完整备用）** | 行重要判断，列结论、充分/初步/未获支持/尚未验证、证据、可说/不可说 | 本套[05证据审查](05_EVIDENCE_AND_OPEN_ISSUES.md)及其逐项来源；优先指向C/N/S4原始run、指标、配对文件 | 把“B本次四指标领先”“LoRA固定P2仍有收益”与“空间单因素”“迁移正收益”“L1优胜”区分。属于证据综合，无统计坐标；新排，不能把等级当效应大小 |
| **T10 工程实践及测量边界（可选/备用）** | 行GPU smoke、指标identity control、worker加载、A/B并发、Prompt并发、CPU缓存；列设备、工作量、前后数值、是否输出一致、适用范围 | `A/06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md`§4–6；`.../required-20261125-loader4/ACCELERATED_HANDOFF.md`；`S2/REPORT.md`性能节与`performance/concurrency*/summary.json`；`K/CAPTION_CACHE_FIXES.md` | 3.05×短测、1.89×并发、2.05×Prompt短测条件不同，不放一根“总加速”柱。缓存是CPU tiny且正式关闭；batch2失败保留，GPU缓存显存未测。来源有表可重排，不能作模型效果证据 |
| **T11 后续实验与验收（核心）** | 行新六组Test、有效迁移对照、B-global、多seed、SCST等步CE、Judge/人评、多维评价设想；列研究问题、冻结输入、必要对照、验收产物、当前状态 | `P/artifacts/stage5-test/preparation_status.json`、`prepared/{plan.json,reuse_audit.json,excluded_diagnostic_ids.json}`；`K/STAGE5_TEST_PREPARATION.md`；`A/PROJECT_STATUS.md`；`docs/report/proposal/sections/technical_plan.tex` | 六组Test仅准备，A/C复用历史，B/D/E/F尚缺；12已知诊断ID、494补充非绝对未接触。SCST/Judge是课程选做优先；知识编辑启发评价只是后续设想。无效果图，重排为可验收任务表，不虚构日期/完成率 |

## 6. 定量加工、图注和来源交付规则

1. **按ID连接，不按行号拼接。** Caption用manifest的`id`连接A/B输出与per-sample指标；任务二用`dish_id`或明确转换后的`id`连接标注与预测。每次先检查唯一ID、缺失/多余和split；同一模型的`qwen-lora/test.jsonl`与`qwen-pair/finetuned.jsonl`是相同结果的副本，不能算两个重复实验。
2. **先固定分母再算比例。** Food500 Test4938、历史任务二Test506、Prompt开发48/414/剩余366分开展示；合法空、合法非空、无效三类分母相同。失败和截断不删除，不只画成功子集。单食材matched/union的分母是食材事件，必须另标覆盖。
3. **不改评价口径。** 保留既有名称规范化/同名合并、精确全名匹配、Schema失败的可读字段规则；不在图表制作时把pizza自动映射cheese pizza或删除重复预测。完整JSON文本的无效输出空hypothesis规则与结构数值的可读字段保留规则不同，不笼统说“Schema失败全清零”。
4. **单位只转换一次。** F1/合法率从0–1转%乘100，配对差转pp乘100；CIDEr原x10单位保留原值，不额外×100；MAE与MSE分开，g与kcal分面。不要绘制跨单位雷达图、将五MSE求无量纲总和或用柱高和宣称综合最优。
5. **不补造显著性。** 历史A/B和任务二Test只有当前运行点估计，没有可用多seed或配对置信区间时不加误差棒/星号。Bootstrap直接读取保存的配对差与CI，不相减各组独立CI；图注写10000次图片级配对、seed42、percentile、未多重校正、Validation开发限制。
6. **选模值与最终epoch分开。** best从`epochs.jsonl/selection.json/best.json`取得，最后`validation.json`不能替代；Trainer上下文结果不能冒充独立推理。曲线显示A的loader变更，不把经过恢复和采样变化的训练描画为一条完全未变轨迹。
7. **案例保持不利结果。** 核心Caption至少一正一反；任务二至少一个自主模型更好的反例或大数值失败；Prompt保留P1/P4失败和P2代价。案例图显示原图/ID/split/抽样理由/GT/原始预测，目的抽样不能给总体准确率。对图像不可确认的内容只说“相对标注不匹配”。
8. **架构与状态用视觉语义区分。** 已运行模块实色，计划/未完成虚线；冻结参数与可训练参数用不同图标；不能把引用论文图或旧开题方案当本项目当前实现。Qwen只画实际BF16 LoRA路径；Hybrid为V2，旧GRU放历史附录。
9. **图注最低信息：** 任务、split及N、模型/Prompt版本、checkpoint或best来源、核心设置、指标单位、失败分母、一次seed/CI范围、精确仓库相对源路径与JSON键/CSV列。完整图表数据可在后续绘制时另导出至`outputs/`，不改原归档；不自动入Git暂存或上传。

## 7. 按汇报时长伸缩的最小材料组合

时长未确认，先保留材料层级。核心组合为F01/F02、F03+T03+F05、F06/F07、F08+T04–T06+一组F14、F10–F12精简组合、T09/T11。T01可与开场任务图合并。F04训练曲线、T07完整Prompt筛选、F09详细诊断、F13和T10工程移入扩展或备用。

这个组合保留自主结构、正式Test、代表性失败和当前未决问题；Prompt矩阵只承担“基线诊断与适配收益分离”的研究任务。后续真正绘制前，应依据本文件逐项读取数据、验证链接和查看所选原图，再决定版式；本轮没有新建图像或PPT，现成图的复用决定也不意味着已经修改其源文件。


归档说明：本文中的 `reports/` 证据路径保留原实验定位；完整归档不随 Git 提交。已提交的精简证据、来源哈希及领取说明见[实验依据](../experiments/midterm-20261202/README.md)。
