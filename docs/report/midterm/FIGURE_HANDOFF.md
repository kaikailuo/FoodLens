# FoodLens 中期报告绘图交接清单

适用正文：`foodlens_midterm.tex`；A/B、Hybrid V2及Qwen+LoRA已替换为提供的PDF，图1总体架构与图13研究流程已替换为原生LaTeX/TikZ。后续修订保留以下 `label` 和正式图题。书面报告与PPT共用同一事实版本；外部绘制图建议交付SVG或drawio源文件及嵌入字体的PDF，原生流程图由报告直接编译。此清单只交接实际需要的图，不启动模型实验。

V2原有5个图件占位，2026-12-06已全部替换；提供的PDF及SHA-256见[来源记录](figures/architecture/README.md)，图1和图13的TikZ文件及引用位置见[流程图说明](figures/flowcharts/README.md)。以下保留原绘制要求供后续修订核对，不表示外部提供的图已逐项满足全部要求。神经架构图的冻结模块用浅灰底和锁标识，可训练模块用蓝色边框，LoRA增量分支用橙色；流程图沿用报告蓝、青、灰配色，待正式验证阶段用虚线边框。图1实线为推理数据流、虚线为评价真值、点线为初始化复制；图13箭头为研究推进关系，末段虚线表示尚未完成。训练标签不进入推理支路，推理反馈只接已生成Token。为避免合稿后页码变化，以下以章节号和稳定label定位。

## 1. 两任务总体架构

- **正文位置与标识：** 第2章，`fig:system-overview`。
- **正式图题：** FoodLens 两任务总体架构与阶段完成状态。
- **设计目的：** 说明自主Caption是起点，结构化理解是任务扩展；两任务共享视觉问题、数据契约及评价机制，明确完成与计划。
- **模块及连接：** RGB输入分别连到Caption A/B（Food500监督）与Hybrid V2、Qwen M0/L0（课程营养监督）；Caption输出连四文本评价，record输出连规范化JSON文本、名称、重量及五维营养评价。训练标签虚线接训练目标，禁止进入推理支路。Caption A到Hybrid只画初始化权重加载箭头，标记`visual.features.*`及“源骨干冻结，收益待对照”。SCST从正式CE模型分出，Judge/人评接图像与候选，分别标注“SCST首轮对照完成，收益未确证”和“Judge/人评待正式评价”。
- **维度：** 自主输入`b×3×224×224`；Caption为可变长Token序列，4210词表；Hybrid为类别序列155词表项（151真实食材＋4特殊符号）、每项1个重量、整餐5维。Qwen使用Processor像素预算，不画成与自主模型统一224输入。
- **禁止：** Caption文本→Hybrid的级联；把食物图像与营养标签同时输入推理；复制GRU/投影/词表的迁移箭头；将SCST画为已确证收益、将Judge画为已完成正式评价；将正式LoRA标QLoRA。
- **依据：** 原实验归档中的模型/CLI及任务二运行记录，定位见[中期实验依据与来源映射](../../experiments/midterm-20261202/README.md)，对应正文第2、3、4、6章。报告附录已删除；下文K、C、N等简称仍指原归档内路径。旧开题`figure06_system`只能作为版式参考，不能原样复用。

## 2. 自主Caption A/B并列架构

- **正文标识：** 第3章，`fig:caption-architectures`。
- **正式图题：** 自主描述模型A与B的视觉条件及文本生成路径。
- **A连接及张量：** RGB→冻结ImageNet ResNet18→`b×512×7×7`→GAP `v: b×512`→线性+tanh `z: b×256`。z分两路：初始化单层GRU隐状态；与每步词嵌入`b×256`拼接成`b×512`输入。GRU状态`b×256`→4210词logits。
- **B连接及张量：** 同ResNet网格→49个512维Token→投影256＋二维正弦位置→2层视觉Transformer Encoder→memory `b×49×256`。文本词嵌入＋一维位置→2层因果Decoder；cross-attention Q来自文本、K/V来自视觉memory；4头，FFN1024，Dropout0.1→4210 logits。
- **训练/推理：** teacher forcing输入右移真值；自回归反馈用虚线。标因果mask、PAD mask；图注注明省略残差与LayerNorm。正式greedy64，缓存关闭。
- **禁止：** A只用z初始化而不画每步拼接；B省略视觉Encoder；箭头把真值下一个Token直接送入当前预测；将A/B整体差异称为纯空间消融；给未正式完成的B-global添加分数。
- **依据/可复用：** K/foodlens/models.py，C两组run.json；开题`figure07_caption`可作为图形基础，参数以本稿正式运行配置为准。

## 3. Hybrid V2类别与数值联合预测

- **正文位置与标识：** 第4章，`fig:hybrid-v2`。
- **正式图题：** Hybrid V2 类别级结构化膳食预测架构。
- **目的：** 清晰展示自主结构化适配，特别是类别与对应重量的状态对齐、独立整餐头及迁移边界。
- **视觉路径：** RGB→冻结ResNet18→`b×512×7×7`。网格展平→线性512→256＋二维位置，直接得到`b×49×256`memory；另一路GAP得`v:512`→tanh投影`z:256`。
- **矩阵排布：** 对单图只合并H/W轴，`512×7×7 → 512×49 → transpose → 49×512`。PyTorch Linear的`W_g:256×512`、偏置`b_g:256`，故`M_i = X_i W_g^T + 1_49 b_g^T + P_2D`为`49×256`；与正文公式（11）及`flatten(2).transpose(1,2)`保持一致。冻结的仅是ResNet骨干，投影、类别Decoder和回归头均可训练。
- **类别路径：** 151完整名称类别＋PAD/BOS/EOS/UNK，词表155；固定ID升序序列；类别嵌入256＋位置→2层类别Transformer Decoder（4头、FFN1024、Dropout0.1）；视觉memory直接供cross-attention，无视觉Encoder。输出155 logits。推理约束仅允许EOS或递增食材ID；greedy128、最多32项。
- **重量细节插图：** `h_(j-1) → c_j`表示分类；**消费c_j之后的**`h_j`与z拼接512维→MLP `512→256→1`＋Softplus→`w_j`。同一`h_j`同时可预测下一类别，不能把重量接到消费前状态。
- **整餐路径：** `[v;z]`共768维→MLP `768→256→5`＋Softplus，依次W/E/P/F/C。类别映射＋重量＋五维数值→程序确定性JSON组装；不是语言Token生成JSON符号。
- **损失/迁移侧栏：** 类别CE＋Train统计标准化SmoothL1重量＋标准化SmoothL1整餐，权重各1。仅`visual.features.*`从A复制，源冻结，未证明任务知识迁移；投影、GRU、embedding、类别头及回归头标不复制。
- **禁止：** GRU、词级食材拆分、SEP边界；视觉Transformer Encoder；用单项重量求和强制整餐总重；把155写为真实食材类别数；展示没有实测的A0/A1/A2收益柱。
- **依据：** K/HYBRID_V2.md、K/foodlens/models.py的Hybrid、K/foodlens/losses.py、N/hybrid-transfer/run.json。旧开题`figure08_hybrid`是Legacy结构，必须重画。

## 4. Prompt与LoRA研究设计流程

- **正文位置与标识：** 第5章，`fig:prompt-study`。
- **正式图题：** 异常诊断、指令筛选与模型--指令交叉研究的证据层次。
- **目的：** 区分诊断、开发和确认，展示Prompt与参数两种干预，避免把414 Validation当成新Test。
- **流程：** 历史P0 Test506空零428→目的选取12 Test诊断（E1/E2/E3/E3b、6组换图控制）→48 Validation比较P0--P4、按冻结门槛选P2→完整414 Validation（包含48开发图）→3模型×2推理Prompt矩阵→新六组Test“准备完成、预测未齐”。最后一步虚线，不能画结果。
- **矩阵：** 行M0、L0（P0训练）、L1（P2重新训练）；列P0/P2推理，单元A/B、C/D、E/F。训练两Adapter均用P0生成Val选模；L1不是续训L0。训练2338、开发414；保留训练内/独立推理上下文差别说明。
- **维度/数目：** 此图无神经张量维度；标清样本数、数据划分及6条件，每组414，不写成2484独立图片或6次独立训练。
- **结果标注如需：** 仅加当前Val的Micro-F1（11.302/23.988、50.389/49.849、50.493/50.895%）；固定P2 LoRA差+25.861pp及CI。差值CI不能由两单模型区间相减；主F1新旧差跨零。结果正文已有表，不必全部挤图。
- **禁止：** 12例估总体准确率；P4零空率=100%成功；48筛选后366当独立Test；494称绝对未接触；新六组Test已完成；强行画出内部知识编辑机制。
- **依据：** E、S1/S2/S4/S5原始报告与CSV，正文第5章。

## 5. Qwen3-VL与语言注意力LoRA适配（新增）

- **报告位置与标识：** 第4.2节，`fig:qwen-lora`；放在实际LoRA训练条件后、历史Test比较前。
- **正式图题：** Qwen3-VL与语言注意力LoRA的结构化任务适配。
- **主连接：** RGB→冻结Processor/视觉patch输入→冻结视觉Transformer→冻结merger/视觉语言连接→语言视觉Token；固定Prompt经tokenizer/embedding接语言序列；二者进入冻结Qwen语言基座，在语言self-attention的Q/K/V/O旁画可训练LoRA支路；logits→自回归JSON文本→Schema解析→同一结构化评价。Processor是确定性预处理，不是训练神经模块。
- **已核验维度：** 基座与Processor固定`ebb281ec70b05090aa6165b016eac8ec08e71b17`。归档config：视觉24层、宽1024、16头，patch16、spatial merge2，视觉输出宽2560；图像Token数随图像尺寸变化，标`N_vis×2560`而非固定49。语言36层、hidden2560、FFN9728、词表151936；32个Query头、8个KV头、head_dim128。可在图注标DeepStack视觉层索引5/11/17及冻结的侧路，主图无需展开所有层。
- **LoRA细节框：** 对任一线性层`W: d_out×d_in`，画冻结主支路`Wx`及橙色`A:8×d_in → B:d_out×8 → α/r=2`，两支相加。Q投影为`2560→4096`，K/V为`2560→1024`，O为`4096→2560`，分别接对应形状的A/B。36层×4处=144目标模块，合计5,898,240可训练参数；r8/alpha16/dropout0.05，BF16，无量化。其余参数含视觉塔、merger、embedding、MLP和基座注意力均冻结。
- **训练/推理区分：** 训练输入含图像、Prompt及右移的assistant答案，CE仅监督assistant答案（含EOS）；图像、用户Prompt及padding标签屏蔽。推理输入仅RGB+固定Prompt，自回归greedy512，不接参考答案。标训练2338、Val414和checkpoint选模；P0/P2是固定指令选择，不是模型新增模块。L1从同一基座重新初始化Adapter，不画成L0续训。
- **禁止：** 把视觉塔或merger标为LoRA训练对象；写QLoRA/NF4/4-bit；凭语言hidden2560将Q投影误画成2560输出（实际Q为4096）；固定图像Token为49；接入Hybrid或Caption输出文本；把全部JSON字段准确性归为格式生成；把深层内部知识机制画成已验证结论。
- **来源：** `A/07_Training_and_Evaluation_Configs/base_models/Qwen3-VL-4B-Instruct/config.json`、`N/qwen-lora/trainer/run.json`及K的Qwen训练实现。导出PDF嵌入字体，另交SVG/drawio源与300 dpi以上PNG；最终尺寸建议15--16cm宽。

## 6. 已完成图表，无需手绘

- `figures/caption_validation.pdf/png`：既有逐轮Val CIDEr曲线，附标准库+PGFPlots生成脚本，标A最佳24、B最佳21与A加载器切换；不是新训练。
- `figures/cases/`四张原图：两张Caption Test、两张任务二历史Test；文件名保留样本ID，正文已有参考、模型输出与负面分析。替换版式时不得改图/答案对应关系；目的选样标识要保留。
- 所有实验结果表已从真实指标写入LaTeX；不需要用手绘柱形图代替完整MSE或失败计数。
- V2新增`figures/quantitative/`六组PDF及350 dpi PNG：Food500冻结流程、Caption四指标与截断、历史Test名称识别、六组Val交互、输出状态堆积、主要配对差值区间。统一脚本为`tools/plot_v2_results.py`，输入文件SHA-256随`source_manifest.json`保存。它们均已嵌入正文，无需绘图同学重做；配对区间直接读取历史Bootstrap产物。
- 第3.6和4.4节已经组织成原图、参考、模型输出、指标和分析的统一案例卡，第5.4节保留Prompt案例。保留真实ID与目的选样标注，禁止为了美观改动预测文本或数值；图中加粗仅为阅读强调。

## 7. 替换与验收

外部图件以矢量PDF置于`figures/`，正文通过figure及includegraphics引用；图1和图13分别通过`\input{figures/flowcharts/system_overview.tex}`和`\input{figures/flowcharts/prompt_study.tex}`直接编译，修改对应TikZ源文件即可。保留label和正式caption，不得同时保留两个同名label。运行`build.ps1`，核对图号、引用、字体、文字尺寸与箭头，检查图中状态不超出正文证据。建议报告宽度约15cm，最小文字在最终尺寸可读，PPT按同源矢量重新排版。成员实际贡献及教师最新日程不属于绘图者可推断的信息，本清单不代替人工确认。
