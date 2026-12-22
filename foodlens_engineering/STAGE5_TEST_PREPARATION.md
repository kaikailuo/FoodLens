# Stage5 Test 工程准备

本轮仅工程准备/历史核验/CPU测试，未训练、未调用真实模型推理、未计算六组正式Test结论；没有自动关机或重启逻辑。

## 入口与冻结输入

从 `foodlens_engineering/` 执行，使用现有 foodlens venv。新增入口 `python -m scripts.stage5_test`，prepare 与 execute 分开，prepare 不加载模型。正式冻结目录为 `artifacts/stage5-test/prepared/`。准备命令为：

```bash
python -m scripts.stage5_test prepare --out artifacts/stage5-test/prepared
```

该目录独占创建，拒绝覆盖。已准备好后，切换GPU并获得正式执行授权，使用下面一个执行命令完成缺失组推理、合并、两种评价范围和统计：

```bash
python -m scripts.stage5_test execute --prepared artifacts/stage5-test/prepared --out artifacts/stage5-test/run-test506-v1
```

安全中断后使用完全相同的命令增加 `--resume`。输出目录存在时，未指定resume或不是已绑定Stage5运行均拒绝执行。CLI明确拒绝无CUDA的正式执行，不回退CPU推理。不会启动训练或调用shutdown/reboot。

## 矩阵与复用判定

A/B=M0，分别P0/P2；C/D=L0(P0训练)，分别P0/P2；E/F=L1(P2训练)，分别P0/P2。L0/L1均固定checkpoint-441。Prompt全文及模型、Processor、BF16/none、逐图片batch1、Greedy512等配置来自Stage4。所有权重/配置、源代码、Test标注、RGB图片和推理输入均保存指纹；execute/resume核验。指纹用于产物完整性，Prompt版本仍使用稳定ID及完整文本。

A与C均可复用，分别使用 `artifacts/required-20261125-accelerated/qwen-pair/original.jsonl` / `finetuned.jsonl`。核验依据保存在prepared/reuse_audit.json：

- 两组完整506条、ID唯一且与原Test一致；raw、Token或明确失败记录完整。
- 原执行器 `.runner/qwen-pair/status.json` 记录实际成功命令、输入及输出哈希，预测哈希一致。
- 旧protocol的qwen_config和processor_signature与Stage4一致。
- 归档完整源码快照的SHA与旧protocol运行时源码SHA完全一致；从该代码确认固定P0以及原Greedy/512/图像/加载路径，generate_qwen函数AST与当前一致。没有因为缺后来新增的prompt_id字段而拒绝。
- C的实际命令经best.json指向checkpoint-441，指针、Adapter权重和配置均与当时输入哈希一致。基础模型与Processor文件亦核对历史指纹。
- 原protocol不改写。正式合并侧车使用冻结的完整字段，并嵌入原protocol、证据链和源文件哈希，明确表示复用。

因此仅B/D/E/F待推理，共2024条，12个互斥分片。每组169/169/168。全局最多3个worker动态领取任务，不设置组间等待屏障。

## 诊断排除名单

原Test506张。已恢复三个历史报告目录中E1/E2/E3/E3b/E4的8份实际predictions记录；同时提取记录ID、image_source_id及image_path，覆盖E4交换输入。去重排除12张，补充子集494张。

`excluded_diagnostic_ids.json`记录每个ID的来源文件、行号、字段及SHA。E1–E4实际记录均可恢复；对于从未记录的人工图片查阅，无法保证完整追溯。因此补充子集应称“排除已知诊断/Prompt开发样本的Test子集”，不能声称绝对未接触的独立留出集。计划中未执行的E5/E6不视作实际暴露。全量基线评价不等于样本级Prompt开发，未因此排除全部506张。

两个范围共用六组预测，不重复推理。prepared包含RGB-only test506.jsonl、test_supplement.jsonl、三个分片、排除名单、全文Prompt、qwen配置、reuse_audit和plan。

## 安全恢复及失败处理

沿用Stage4全局队列及原CLI/观察包装器，不修改模型代码。新分片每次尝试使用独立目录；进程正常结束并核验完整ID和全部控制协议后，才写带预测/协议SHA与任务指纹的done.json。解析错误、Schema错误、截断、正常空输出及非OOM运行失败记录都保留。

中断的无完成标记分片不得复用，保留原尝试另开目录重跑。完成标记存在但哈希、ID或协议不符时立即拒绝，不默默重算或覆盖。若旧worker仍存活则拒绝重复启动；建议SIGINT/SIGTERM安全中断，不使用kill -9。OOM日志保留后全局并发3→2→1有限降级；不改精度、图片、生成长度或模型。所有尝试的失败均留存，完整结果与瞬态OOM重试日志应一并查看。

合并逐行保留源预测、按原Test ID顺序排序；原子发布组目录和评价目录。不完整合并/评价尝试保留，恢复时另开尝试目录。评价缓存绑定六组预测、标注、两个总体ID、指标及bootstrap配置，避免复用不相符结果。独占文件锁防止同一输出目录并发执行。

## 评价与输出

仍调用evaluate_records、score_record_texts；保持精确匹配、全样本分母和失败规则。JSON中保留全部结构/重量误差、五项MAE/MSE、语料文本指标及既有补充指标；CSV同时列食材重量匹配/并集误差。四项文本指标不省略METEOR；Java若不在PATH，使用现有历史JRE路径，资源缺失则停止。

两总体各10,000次、seed42图片级配对bootstrap，复用Stage1–4的充分统计/aggregate函数。Micro等在每个共享ID重采样上重算，保留重复样本；CI为配对差值的2.5/97.5 percentile。10项比较：D−B/F−D/F−C；B−A/D−C/E−C/F−E/C−A；(D−C)−(B−A)、(F−E)−(D−C)。每项报告Micro、Sample Macro、Precision/Recall及五项MAE。

输出目录布局：

- `matrix/A`至`matrix/F`：完整预测、完整/追溯protocol、完成指纹。
- `jobs/<group-shard>/attempt-*`：分片输入路由、命令、日志、原始预测、协议、逐样本耗时/Token及完成标记。
- `results/comparison506.csv`、`comparison_supplement.csv`。
- `results/full506_metrics.json`、`supplement_metrics.json`，以及两总体的`*_paired_bootstrap.csv/json`和共享重采样NPZ。
- `excluded_diagnostic_ids.json`、`actual_commands.jsonl/json/sh`、`gpu.jsonl`、`integrity.json`、`status.json`、`summary.json`。

不自动撰写研究报告、生成结题图或展开研究结论。

## CPU 验证记录

16项不同的Stage5测试均通过：首轮14项（含六组小合成数据原四文本指标实算）通过；随后新增完整mock506流程/恢复及中断测试，15项快速回归通过，四文本指标未重复实算。日志在 `artifacts/stage5-test/cpu-tests/`。覆盖矩阵路由、旧字段缺失且有证据时允许复用、Adapter错误拒绝、506分片、交换图片排除、源行合并、失败分母、配对统计、完成标记损坏拒绝、全局调度、恢复与防覆盖、无卡不回退推理。

首次只读核验遇到2GiB无卡内存限制：既有哈希函数一次读入大型权重导致准备进程退出137。旧partial准备目录保留；Stage5工具改用1MiB分块哈希，后续核验完成。没有加载模型或降低模型精度；模型核心和评价实现未修改。

历史元数据限制：旧506张预测没有逐图RGB哈希，复用依据是原Test清单/路径、成功命令、源码和固定课程数据来源；不能补造过去的逐图哈希。本次为全部506张当前RGB文件冻结了哈希，正式执行前及结束时都会复核。所有能够恢复的诊断执行记录已列出；未留记录的人工查阅无法排除。

Stage 5 从环境变量 `FOODLENS_REPORTS` 指定的目录读取历史报告，默认使用工程目录下的 `../../reports/`。运行前将 Java 加入 PATH。
