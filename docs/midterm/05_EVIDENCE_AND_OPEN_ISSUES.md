# FoodLens 研究证据、限制与后续验证

截止 2026-12-02（北京时间）。这是科学证据及尚缺实验的记录，不是等待用户答复的确认清单。未启动任何新训练、模型推理或评价协议修改。

## 1. 证据定位约定与等级

所有路径均相对仓库根；为使长路径可读，按下表展开。这里记录可在本地追溯的文件；归档目录和 `reports/` 当前属于本地资料，不能假定干净 Git 检出自动具备。分享这五份文档时应连同授权的数据包领取说明提供资料位置，不把100MB归档直接加入Git。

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

证据等级：**证据充分**＝当前条件下有明确原始结果和可核依据；**初步支持**＝积极趋势但验证覆盖有限；**未获支持**＝不足以证明命题，不能自动解释为相反命题成立；**尚未验证**＝正式实验或相应检验未执行。等级必须连同适用总体和限制一起读。

优先读取：[原始实验索引](../experiments/midterm-20261202/README.md)、[项目状态](../experiments/midterm-20261202/README.md)、[历史缺失清单](../experiments/midterm-20261202/README.md)。数字总表在 [02_EXPERIMENT_RESULTS_AND_FINDINGS.md](02_EXPERIMENT_RESULTS_AND_FINDINGS.md)，本文件侧重为什么能或不能这样表述。

## 2. 重要结论—原始证据—允许表述

| 编号／命题 | 等级与适用范围 | 具体证据文件／字段或位置 | 允许表述及限制 |
|---|---|---|---|
| Q01 两种自主Caption已完成正式比较 | 证据充分，本次4938 Test | `C/{caption-a,caption-b}/run.json`、`epochs.jsonl`、`test.jsonl`、`test_metrics.json:samples/scores` | A/B真实训练，B四指标点估计更高；单seed、整体结构多因素变化 |
| Q02 B全面改善所有质量 | 未获支持 | 同上 `truncated`，A57、B139；原始反例见02 §4.4 | B截断更多且有明显内容失败；不能只呈现领先指标 |
| Q03 空间信息单独造成优势 | 尚未验证 | `K/foodlens/models.py:CaptionB`、`A/EXPERIMENT_INDEX.csv:EXP-065/075` | B-global只有smoke，无正式控制；A/B还改变Decoder、参数量等 |
| Q04 Food500冻结数据可追溯 | 现存文件完整性证据充分；完整历史映射证据有限 | `D/caption_manifest.jsonl`、`caption_data_lock.json`、`sources.json`；`docs/reviews/FOOD500_MANIFEST_FINAL_20261124.md` §3–7 | 可复核manifest与来源指纹；不能宣称缺失构建附件已补齐或所有近重复已人工排除 |
| Q05 Nutrition保持原划分且存在分布差异 | 证据充分，现存标注 | `D/annotations/{train,val,test}.jsonl:target.items/total_weight_g` | Val更复杂、OOV和重量不守恒影响解释；不按结果重划分 |
| Q06 Hybrid V2完成结构化端到端预测 | 证据充分，该次506 Test | `N/hybrid-transfer/{run.json,test.jsonl,test_metrics.json}`、`K/HYBRID_V2.md` | 自主类别生成＋重量／整餐回归已运行；JSON程序组装，不是自由JSON生成能力的同难度比较 |
| Q07 Caption任务知识迁移已产生正收益 | 未获支持 | `N/hybrid-transfer/run.json:transfer`；`C/caption-a/run.json:train_config.model.frozen_backbone/train_config.unfreeze_layer4_epoch`；`K/foodlens/models.py:VisualEncoder.train/transfer_visual_backbone` | 只复制冻结CNN，未复制学到的投影／GRU；无无迁移控制；参数不变属配置代码推断，缺张量逐项复核 |
| Q08 L0在历史Test优于Original和Hybrid主要指标 | 证据充分，固定P0的506 Test点估计 | `N/qwen-pair/original_metrics.json`、`N/qwen-lora/test_metrics.json`、`N/hybrid-transfer/test_metrics.json` | 名称F1、五项MAE/MSE和四文本均有值；无历史Test差值CI和多seed，不能推断普遍显著性 |
| Q09 Original合法空内容是真实生成 | 证据充分，历史506 Test | `N/qwen-pair/original.jsonl:raw`，428空且五字段全零；`reports/experiment_audit_2026-11-29/original_qwen_statistics.json:definitions/counts` | 不是解析器误置零；不据此断言模型没有视觉能力 |
| Q10 Prompt条件改变Original行为 | 证据充分，受测诊断及414开发Val | `E/experiment_comparison.csv`、`E/evidence/E4_paired_analysis.json`；`S4/comparison414.csv` A/B；`bootstrap/paired_bootstrap.csv:B-A` | P2减少空、提高Recall与Micro，也降低Precision／Schema、恶化碳水；未识别内部机制 |
| Q11 LoRA收益仅仅是原Prompt缺陷 | 未获支持 | `S4/bootstrap/paired_bootstrap.csv:D-B/name_micro_f1` +25.861pp [22.933,28.787]，五MAE差区间均<0 | 固定P2仍有适配收益；限定这批Val，不把其CI转移到历史Test |
| Q12 P2训练L1明确优于L0 | 主Micro未获支持，部分指标初步支持 | 同文件 `F-D/F-C/E-C`；`S4/matrix414/*/metrics.json:totals` | F−D Micro CI跨0；Recall/Macro趋势与蛋白MAE有积极结果；E的蛋白MSE反而更高，不能全面胜出 |
| Q13 微调明显依赖匹配Prompt | 未获支持于当前两Prompt | 同文件 `E-F`、`(F-E)-(D-C)` | 主要Micro差／交互跨0；未检验等价性，也没覆盖其他Prompt扰动 |
| Q14 FP比例下降说明视觉幻觉减少 | 未获支持 | `S4/comparison414.csv:ingredient_hallucination_rate`；`K/foodlens/metrics.py` 定义 | 是全名不匹配代理；复合／原子名称、粒度和可见性均可能影响，需视觉Judge／人评 |
| Q15 正式六组Test已完成 | 尚未验证 | `S5/preparation_status.json`、`K/STAGE5_TEST_PREPARATION.md`“矩阵与复用判定” | A/C有历史Test；B/D/E/F尚缺2024条预测，不能用六组414 Val替代 |
| Q16 SCST／Judge效果已得到验证 | 尚未验证 | `A/PROJECT_STATUS.md`；部署`REPORT.md` §5–6；`K/IMPLEMENTATION_STATUS.md` | SCST有真实GPU反传smoke；无正式SCST/等步CE、Judge、人评结论 |
| Q17 知识编辑启发评价是已有成果 | 尚未验证 | `S4/REPORT.md`首段、`A/PROJECT_STATUS.md`与用户研究范围 | 仅后续研究设想；当前Bootstrap交互不改称知识编辑研究 |

## 3. 需要独立强调的迁移审查

研究问题是“任务一训练出的知识是否有助于任务二”，而不是“能否从一个checkpoint复制张量”。当前V2的迁移范围只有 `visual.features.*`，源A的骨干全程冻结，BatchNorm也固定为eval；Caption学到的投影、GRU和词表行均未复制。因此即便补一个同ImageNet初始化的无迁移分支，若初始化实际相同，也没有形成要检验的任务一学习干预。

来源：`N/hybrid-transfer/run.json.transfer.modules/parameters/copied_tokens`；`C/caption-a/run.json.train_config.model`及解冻配置；运行时源码快照 `reports/experiment_audit_2026-11-29/source_files/snapshot/{caption-a,hybrid-transfer}/foodlens/models.py` 的 `VisualEncoder` 与 `transfer_visual_backbone`；同目录 `training.py` 解冻触发条件。两份models.py SHA256均为 `332bd53c81aa16ecbd0264e21b12211eef65aa2a555fa242787f374bfacb1eb0`。

可证的是模型适配、权重加载和端到端训练链路；参数未更新是上述代码／配置支持的推断。归档不含源A、官方ResNet与Hybrid权重张量，不能说本轮已经逐tensor比较。未来迁移实验应先定义可发生变化的源表示，再在开发集冻结无迁移／有效视觉迁移控制、初始化和训练预算；不沿用Legacy的A0/A1/A2名称来冒充V2已完成对照。

## 4. 历史结果之间的差异及处理原则

| 看似冲突的材料 | 实际原因／本轮核验 | 最终采用方式 |
|---|---|---|
| 根README称只有Windows CPU，归档有GPU结果 | README是早期状态；11月25日以后有真实Linux/CUDA训练、日志及预测 | 用带日期的归档原始证据描述新成果，保留根文档原貌；不改写其历史状态 |
| 第五章Hybrid是GRU/SEP、实际V2是Transformer类别 | 11月23日V2协议替代旧方案 | 图／正文用V2；旧figure08只能历史附录，不声称GRU迁移已完成 |
| 方案A0/A1/A2与实际transfer | 当前只复制CNN；没有三组正式实验，源CNN未适配 | 展示计划与实施差异；不因实验名Transfer推导收益 |
| Caption A原始／accelerated多目录 | 原始训至12轮后保留checkpoint，改worker与调度继续 | 只算一次连续训练历史；从epoch13随机增强轨迹改变，不称完全等轨迹复现 |
| A/B/Hybrid根validation.json与best不同 | 保存的是末轮29/26/18；最佳分别24/21/13 | 最佳Val用epochs.jsonl的selection/improved；Test用test_metrics和协议指定checkpoint |
| L0训练内Val F1=.496411，独立C=.503885 | Trainer混合精度包装forward与独立PEFT上下文不同 | 选模表与独立矩阵分开；不挑高分混用 |
| L1训练内=.508910，独立E=.504933 | E复用门禁不通过，实际独立生成E；见`S4/E_reuse_check.json` | 两份都保留，不叫数据缺失或把训练内结果当E |
| Stage1/3/4同叫A/B/C/D | Stage1 B/D是P1；Stage3/4 B/D是P2 | 所有图表直接写M0/L0/L1及P0/P1/P2 |
| qwen-lora Test与qwen-pair finetuned各有文件 | 原始预测SHA相同 `4e10f8af0ce4c9ba2484f8aad709232aa676568d598b38b8d18e8ce8c0798436` | 属复用，不作为独立重复结果计数 |
| “155类食材” | 151真实类别＋4特殊符号 | 主文明确151；旧smoke表述不能原样沿用 |
| “Macro-F1” | 代码是每图F1平均 | 写Sample Macro／逐图平均，不叫食材类别Macro |
| “CIDEr训练DF固定”与离线代码不同 | SCST reward用训练DF；score_captions离线用评价reference corpus | 依据实际metrics protocol；不能跨split直接比CIDEr，也不把离线参考统计误称训练泄漏 |
| “Schema失败清零”与部分误差不一致 | 结构指标保留可读字段；文本指标无效输出为空字符串 | 两套实际规则分别说明，不重新修改协议取得好看数字 |
| 早期数据审计BLOCKED与最终Food500冻结通过 | 审计与修复属于不同阶段 | 以最终manifest／锁定报告为当前依据；早期阻塞作为解决过程保留 |
| 12例E3b很好、48例P4却格式失败 | 有意选样与更广Val不同；同模板跨样本不稳 | 小样本诊断不当正式泛化结果，P4失败正常纳入 |
| 报告说完整补充指标，六组没四文本 | 实查matrix414及metrics414只有结构、数值等；训练内text另存 | 不补造六组四文本；将覆盖缺口明确列出 |
| 图像hash完整与构建证据缺失 | 当前文件完整性与历史映射正确性是不同问题 | 两者并存，不用一个证据替代另一个 |

环境／版本也需区分：正式记录Linux/Python3.12.3、torch2.8.0+cu128、RTX5090；Qwen为transformers4.57.1/peft0.17.1、BF16无量化。服务器nvidia-smi的CUDA支持上限不是PyTorch实际runtime。来源 `A/06_Other_Experiments/experiments/deploy-20261125-1215/REPORT.md` §1–2和各run.environment。

## 5. 本轮独立核验：做了什么、没有证明什么

### 5.1 归档完整性检查

对照 `A/10_Archive_Manifest/SHA256SUMS.txt`，本轮逐文件流式SHA256核对 **2212份文件，0缺失、0不匹配**。这验证下载／解压后的清单内容，不能证明每份旧报告的科学解释都正确，也不能复原原本未收入的材料。归档旧`INTEGRITY_CHECK.md`的2177是当时“本地源文件”复核数量，统计对象与哈希清单不完全相同，不能误判冲突。

核验脚本与输出：`outputs/midterm_analysis/verify_archive.py`、`local_verification.json`。Windows长路径需按文件系统支持处理；普通短路径检查最初误报的4项经扩展路径全部找到，最终没有缺失，不列为研究材料缺口。归档原件未修改。

### 5.2 数据集检查

直接解析 `D/caption_manifest.jsonl` 和 Nutrition三个JSONL，重计split／唯一图／类别／OOV／食材数量与重量分布，核对manifest及标注SHA与冻结锁／sources一致。现存Food500 manifest SHA：`9d85e824a84a87e3c790dec34e8df8064586d1d368b3dc6d8a0ffc7d8d417485`；Nutrition三标注SHA见 `D/sources.json`，02给统计口径。

只有少量图片随包提供，本轮未重新对全部图片解码、重建图文映射或人工裁定近重复；这些只能引用历史审计并标记缺附件。

### 5.3 预测与指标检查

- 对照 `A/10_Archive_Manifest/prediction_integrity.json` 本轮重查10份主要预测：A/B各4938，Hybrid/L0各506，六组Val各414；行数、唯一ID均一致。另独立检查Original506及六组ID集合对齐。
- 六组CSV的TP/FP/FN重算 `2TP/(2TP+FP+FN)` 与保存Micro一致；合法空／合法非空／无效合计均414；各整餐字段count均414。
- 用标准库从历史三方Test原预测与真值重算名称、逐图F1、Matched／Union重量和五维MAE/MSE，保存值差≤1e-9；Original合法空零428，L0两处预测字节一致。脚本／输出：`outputs/midterm_analysis/check_task2_history.py`、`task2_history_checks.json`。
- 从六组点估计复核既有Bootstrap全部contrast与interaction的estimate，算术吻合；没有新增Bootstrap运行，不把对已有CI的读取说成重新统计确认。
- 定性案例按ID连接归档GT／预测／单样本指标；取例目的与split单独标注。例子只能说明现象，不能估总体频率。

没有重跑模型、没有更换Tokenizer或匹配规则、没有新增模型评分。历史METEOR保存值存在，但本轮未复算；原图片、权重张量、GPU资源峰值也未重测。

## 6. 缺失／未收入／尚无法核验的材料

### 6.1 早期数据与模型审查附件确实缺失

完整清单见 `A/10_Archive_Manifest/MISSING_MATERIALS.md`，合并33项历史路径。主要是：

- Food500六份关键构建证据：`build_summary.json`、`mapping_evidence.jsonl`、`exclusions.jsonl`、`duplicate_groups.json`、`independent_audit.json`、`reproducibility.json`，以及source verification、stratification、inventory等附件。`D/caption_data_lock.json`保留其中六份既有指纹，但指纹不能代替文件内容。
- 早期 `data_manifest_acceptance_20261124` 的 `nutrition_full.json/near_duplicates.json/train_statistics.json/ingredient_vocabulary.json/mapping_full.json` 等；现存标注可重新统计，但不可冒充当年的完整图像审查证据。
- `hybrid_review_20261123/{audit.json,audit.py,class_map.json,order_check.json,per_class_weights.csv}` 等旧附件。旧审查Markdown仍在，证据等级低于可直接复算的原始文件。

影响：不能完整复演历史映射裁决、近重复候选和部分早期Hybrid逐类审查。现存正式预测、配置、训练日志和指标仍可分析，不因此否定所有结果，也不宣称完整证据链已修复。

### 6.2 有意未打包的资源

`A/README.md`明确排除完整图片、基座／Adapter／checkpoint张量、优化器与RNG张量、虚拟环境／缓存和Git对象库；不是下载遗漏。归档保留配置、选模指针、日志、指纹与源码补丁。完整权重的持久领取地址／备份位置未在现有包内形成可直接下载入口，正式复现交接仍需补充。

可据日志研究训练和指标，但无法本轮重载核验实际张量、逐图全部RGB或重新开展推理；也不能仅凭一个git commit声称全部运行源码已纳入main。`A/09_Source_Code/Git_History/{main,loader4}/{log.txt,status.txt,working_tree.patch}`等记录表明运行期存在未提交修改／独立checkout，复现需结合源码快照和tracked diff指纹。

### 6.3 其他覆盖缺口

- 六组独立Val缺四文本指标产物；不等于历史Test四指标缺失。
- 没有V2无迁移、有效视觉迁移、正式B-global、多seed、增强／超参网格、额外预训练骨干完整结果。
- 没有正式SCST与等步数CE、人评／Judge评分、一致性与相关性结果。
- 没有Nutrition课程子集从官方Nutrition5k筛选到当前文件的逐样本来源映射／餐次序列信息；不能按完整官方数据规模宣传项目输入。
- 历史推理没有逐图RGB哈希；当前Stage5冻结哈希不能补造过去逐图指纹。已有成功命令／固定数据来源／输入路径等提供部分支持。
- 教师最新通知、实际口头汇报时长、真实成员已完成贡献不由实验文件自动给出。本轮内容按可伸缩模块设计，不据原计划认定实际署名或锁定最终页数。

## 7. Test接触史与统计限制

历史P0 Original/L0的506 Test是已实际完成的结果，必须正常展示，注明其旧模型／Prompt条件。后来E1/E2/E3/E3b/E4使用其中12张进行样本诊断；不能把诊断后的新Prompt当成在完全未看Test背景下提出。

`K/STAGE5_TEST_PREPARATION.md`“诊断排除名单／历史元数据限制”与 `S5/prepared/excluded_diagnostic_ids.json`记录8份已恢复执行记录，包含换图来源ID与路径，排除12张后得到494。正确名称是“排除已知诊断／Prompt开发样本的Test子集”。人工查阅未完全留痕，不能称绝对未接触的独立留出集。全506主结果和494敏感性分析都应保留，不以剔除后更好看为理由取舍。

Validation也不是未接触留出：P2由其中48张筛选，完整414含这48，剩余366仍属同开发集；L0/L1选checkpoint和研究比较重复使用该集。图片Bootstrap没有覆盖搜索、训练种子与选模不确定性，无多重比较校正。显著的图片级差值支持固定系统在当前总体上的差异，不能直接外推未来校园餐照、其他食材或临床营养用途。

## 8. 后续研究计划与可量化验收

优先级是内容设计建议，不是本轮启动授权；本轮均未执行新模型实验。按“先补证据、冻结开发选择、再评价”推进，不能用Test继续选择Prompt。

| 优先级／工作 | 解决的问题 | 验收产物与条件 | 中期如何讲 |
|---|---|---|---|
| P0 资料交接与协议表 | 清晰复现现有结果 | 基座／Adapter／checkpoint可领取位置、源码快照／补丁、manifest与指纹、各指标单位、训练内与独立协议对应表；不更改旧结果 | 已完成研究的可复现性收尾 |
| P0 补全独立Val文本评价 | 六组对课程文本指标的覆盖 | 用冻结既有六组预测和原四指标入口离线评价；各组414全分母、Java METEOR可用、与训练内分开标记；无需新增推理 | 现有材料覆盖缺口，不伪造结果 |
| P1 冻结Stage5并完成新Test | 开发发现能否在现有Test上复现 | A/C复用证据保留；B/D/E/F各506共2024条；全506及排已知诊断494两范围；四文本、名称、重量、五MAE/MSE、失败与配对区间；披露接触限制 | 近期关键确认，尚未完成 |
| P1 正式B-global | 区分空间输入贡献与整体架构变化 | 与B同数据／训练预算／选模／解码，完整Val/Test与截断，不能用smoke替代 | 自主模型解释性的必要补强 |
| P1 有效迁移对照 | 任务一学习是否帮助任务二 | 明确会更新的源表示；同ImageNet初始化无迁移控制、同V2新头和训练预算；权重差异检查、重复种子；不沿用无干预参数作正迁移证据 | 当前假设未获支持，提出可检验方案 |
| P1 SCST / 等步CE | 区分额外训练和奖励优化 | 同一正式A作为原CE起点；CE续训与SCST追加更新数相同、训练DF固定；四文本、截断与失败、典型语义错误同时报告 | 所选课程方向尚缺正式结果 |
| P1 Judge / 人评 | 指标与视觉事实是否一致 | 冻结样本与匿名规则，四维评分；双人独立原始分、覆盖／解析失败、Spearman与区间、加权κ；保留不一致解释 | 另一个课程方向，需要验证而非宣称Judge可靠 |
| P2 重复性与困难分层 | 当前结果对随机性／长尾有多稳健 | 多seed报告均值方差；未见名、长列表、大份量、疑似近重复／重量不守恒分层；主全样本结果不删 | 强化外推证据 |
| P2 Prompt机制与训练Prompt | 小幅差异是否稳定、是否强依赖 | 独立开发协议下重复训练、受控句级Prompt扰动；预定义主要指标与比较，不用跨零当等价 | 对L1只说初步趋势 |
| P3 知识编辑启发的多维评价 | 新研究设想是否有可操作定义 | 先定义维度、对象、对照和独立数据，再小规模试验；与课程Judge区分 | 仅后续拓展，不挤占必选／选做交付 |

课程中期要求与日期源于 `docs/COURSE_REQUIREMENTS.md` 第五节，详细说明与时间表存在冲突，以教师最新通知为准。后续任务对照责任人和可度量产物可沿用 `docs/report/proposal/sections/team.tex` 的计划框架，但需按实际完成记录更新，不能把计划写成已执行贡献。

## 9. 汇报中应避免的句子及替代表述

| 避免 | 建议替代 |
|---|---|
| “完成75组实验” | “归档75条索引，包含正式结果、条件矩阵、诊断、smoke和未运行计划” |
| “Transformer因为注意力显著胜出” | “本次B整体路线四项Test更高，空间信息单因素解释待B-global验证” |
| “任务一迁移显著提升任务二” | “完成结构化模型适配和视觉权重加载，迁移收益尚无有效对照支持” |
| “100% JSON正确，系统可靠” | “结构合法率100%，但Original有84.585%合法空零，内容与数值仍需独立评估” |
| “优化Prompt解决了Qwen能力问题” | “P2改善完成行为但有精确率／结构／碳水代价，固定P2后LoRA仍有独立Val收益” |
| “新LoRA最好，可以替代旧模型” | “L1/P2是开发候选，主Micro差区间跨零，待冻结后的Test和重复种子确认” |
| “没有显著差别，因此Prompt无影响／模型等价” | “当前数据未检出稳定差异，未开展等价性检验” |
| “幻觉率下降到某百分比” | “精确名称不匹配代理比例下降；视觉幻觉须Judge／人评确认” |
| “全部指标已独立复算” | “历史结构／数值和三文本曾复核；METEOR有保存值但该次缺Java，六组独立Val四文本尚缺” |
| “六组Test已经完成” | “六组414 Validation完成；旧P0两组Test存在，新六组只准备完成” |
| “494张完全独立Test” | “排除已知12张诊断样本后的494张敏感性子集，仍有未记录查阅限制” |
| “推理／训练加速了3倍” | “指定512样本训练短测约3.05倍；CPU缓存和共享GPU并发结果分别报告” |
| “SCST与知识编辑多维评价已有成果” | “SCST仅smoke／代码；Judge与知识编辑启发评价尚无正式结果” |

## 10. 交付边界

本轮新增的是 `docs/midterm/` 五份研究与内容策划文档，辅助检索／算术核验保存在被忽略的 `outputs/midterm_analysis/`。未修改原始归档、原始数据、模型与指标协议；未生成最终PPT、未训练／推理、未自动提交或暂存任何Git文件。后续图表和幻灯片制作应以本轮纠正后的证据边界为准。


归档说明：本文中的 `reports/` 证据路径保留原实验定位；完整归档不随 Git 提交。已提交的精简证据、来源哈希及领取说明见[实验依据](../experiments/midterm-20261202/README.md)。
