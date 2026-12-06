# 完整测试集指标审计（2026-11-29）

本次仅离线读取本地导出包，无训练、推理、API 或服务器连接。完整证据根目录：`external-archive/required-20261125-accelerated`。正式运行归属依据 runner/status、identity、源码快照及预测 protocol；并非本次重新在服务器验证。仓库 README 的旧 CPU 验证范围与本地后来导出的正式运行材料分开理解。

## 完整性与来源


|模型|预测行数|唯一 ID|GT|缺失/多余|
|---|---|---|---|---|
|Caption A|4938|4938|4938|0/0|
|Caption B|4938|4938|4938|0/0|
|Hybrid Transfer|506|506|506|0/0|
|Qwen LoRA|506|506|506|0/0|
|Original Qwen|506|506|506|0/0|


两任务全部预测存在；4938/506 分母保持不变，没有只选成功样本。GT 与预测通过稳定 ID 连接。此前定性分析 manifest 中全部文件哈希仍一致。LoRA 在配对文件中的重复结果不重复计模型。完整预测和 test GT 已随证据包附上，未复制图片或权重。

## 文本指标：原始与独立复算

BLEU-4 为 corpus BLEU，不能平均单样本 BLEU。复用运行快照 caption_metrics.py、text.py 和 CIDEr-D scorer；各运行的评价依赖源码逐字节一致，详见 verification.json。NFKC、小写、word-or-punctuation 分词。BLEU/METEOR/ROUGE 为原始 0..1；CIDEr-D 为 scorer 原始 x10，无额外 x100，sigma=6，DF 使用本次全部测试 reference。任务二用完整规范 JSON（合并排序名称、数值一位小数），无效输出用空 hypothesis 保留分母。


|模型|指标|原始汇总|本次复算|差值|
|---|---|---|---|---|
|Caption A|BLEU-4|0.040044687291256584|0.040044687291256584|0.0|
|Caption A|METEOR|0.10404442658905734|未复算：Java 不在 PATH|—|
|Caption A|ROUGE-L|0.2654590932329213|0.2654590932329213|0.0|
|Caption A|CIDEr-D|0.2447358715850616|0.2447358715850616|0.0|
|Caption B|BLEU-4|0.046409781443755724|0.046409781443755724|0.0|
|Caption B|METEOR|0.11292174820541495|未复算：Java 不在 PATH|—|
|Caption B|ROUGE-L|0.27535694626786095|0.27535694626786095|0.0|
|Caption B|CIDEr-D|0.32329756965999207|0.32329756965999207|0.0|
|Hybrid Transfer|BLEU-4|0.6042591243949241|0.6042591243949241|0.0|
|Hybrid Transfer|METEOR|0.41912165827759545|未复算：Java 不在 PATH|—|
|Hybrid Transfer|ROUGE-L|0.7618330368587601|0.7618330368587601|0.0|
|Hybrid Transfer|CIDEr-D|0.6236265057377884|0.6236265057377884|0.0|
|Qwen LoRA|BLEU-4|0.6492265141032757|0.6492265141032757|0.0|
|Qwen LoRA|METEOR|0.445869088852637|未复算：Java 不在 PATH|—|
|Qwen LoRA|ROUGE-L|0.8123487926787554|0.8123487926787554|0.0|
|Qwen LoRA|CIDEr-D|1.0253070951363288|1.0253070951363288|0.0|
|Original Qwen|BLEU-4|0.24014156211228824|0.24014156211228824|0.0|
|Original Qwen|METEOR|0.23851226175330092|未复算：Java 不在 PATH|—|
|Original Qwen|ROUGE-L|0.5656377552978795|0.5656377552978795|0.0|
|Original Qwen|CIDEr-D|0.0774734661961409|0.0774734661961409|0.0|


METEOR 原始值已找到，但本机 Java 不在 PATH，未下载依赖或换用近似分数，因此本次四指标仅复算三项。补齐 Java 与原 METEOR jar/英文 paraphrase 即可离线复算，不必访问服务器。原始指标保存在 source_files/run；复算原始精度见 recomputed_metrics.json。

## 任务二食材与结构


|模型|Micro P|Micro R|Micro F1|Macro F1|TP/FP/FN|JSON/Schema|截断|
|---|---|---|---|---|---|---|---|
|Hybrid Transfer|0.3916998294485503|0.3901472253680634|0.39092198581560283|0.5181820185784008|689/1070/1077|1.0/1.0|0.0|
|Original Qwen|0.46153846153846156|0.06795016987542468|0.11846001974333663|0.06885745619179703|120/140/1646|1.0/1.0|0.0|
|Qwen LoRA|0.5962616822429907|0.5419026047565119|0.5677840403441116|0.6612171084859438|957/648/809|1.0/1.0|0.0|


上述食材、结构及下列数值指标均与原始汇总一致（绝对差容差 1e-10）；非文本差异明细见 metric_differences.json。名称用 NFKC、小写、规范空白、同名重量合并及全名精确匹配，不引入同义词。无效名称/失败条目保留 FP；缺失/不可解析记录用空食材及数值零向量计算全样本误差。

## 任务二五维数值


|模型|字段|MAE|MSE|样本数|
|---|---|---|---|---|
|Hybrid Transfer|total_weight_g|60.09110671936759|7843.375671936758|506|
|Hybrid Transfer|total_calories_kcal|92.44426877470356|19555.621027667985|506|
|Hybrid Transfer|protein_g|8.454545454545455|164.45110671936757|506|
|Hybrid Transfer|fat_g|6.326877470355732|107.34217391304348|506|
|Hybrid Transfer|carbohydrate_g|7.984782608695652|131.53286561264824|506|
|Original Qwen|total_weight_g|172.12252964426878|51242.81027667984|506|
|Original Qwen|total_calories_kcal|221.28517786561267|89544.83567193676|506|
|Original Qwen|protein_g|15.04683794466403|556.1762648221344|506|
|Original Qwen|fat_g|11.224110671936758|302.44976284584976|506|
|Original Qwen|carbohydrate_g|20.59169960474308|808.9055335968379|506|
|Qwen LoRA|total_weight_g|49.23913043478261|6926.112648221344|506|
|Qwen LoRA|total_calories_kcal|88.649604743083|18189.909782608695|506|
|Qwen LoRA|protein_g|6.2171936758893285|128.69756916996047|506|
|Qwen LoRA|fat_g|5.891304347826087|94.78762845849802|506|
|Qwen LoRA|carbohydrate_g|6.410869565217391|106.05120553359683|506|


重量/蛋白质/脂肪/碳水 MAE 单位 g，MSE 单位 g²；热量 MAE kcal，MSE kcal²。不同单位不合并平均。


|模型|重量口径|MAE (g)|MSE (g²)|条目数|
|---|---|---|---|---|
|Hybrid Transfer|weight_matched|24.674746008708276|1343.9345863570393|689|
|Hybrid Transfer|weight_union|38.27789139633286|3309.7629090267983|2836|
|Original Qwen|weight_matched|31.254166666666666|1518.0222500000002|120|
|Original Qwen|weight_union|50.475288562434415|5327.231149003148|1906|
|Qwen LoRA|weight_matched|19.712957157784743|880.6177115987462|957|
|Qwen LoRA|weight_union|27.991756420878215|2197.05615990058|2414|


matched 仅匹配食材，union 包括漏检/误检并以零补齐；其分母为食材条目数，不是 506 张图。

## 复现与限制

命令（仓库根目录）：`foodlens_engineering/.venv/Scripts/python.exe reports/experiment_audit_2026-11-29/audit.py`，然后以同一解释器运行 `finish_audit.py`。脚本只写审计目录；本次 Python 3.12.14，依赖版本见 verification.json。原始 Linux torch/CUDA 与本地 CPU 环境不同；本次仅评价已有文本/数值，不加载模型。原始运行命令、环境和 Git revision 位于 source_files/runner 及 protocol。完整四项文本指标本次未全部独立复算，不能称全量复算通过。
