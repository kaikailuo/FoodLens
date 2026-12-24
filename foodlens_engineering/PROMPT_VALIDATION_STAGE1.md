# 第一阶段：Prompt 配置与 Validation 实验准备

本阶段仅代码、CPU mock 单元测试和输入准备；没有训练、模型加载或正式推理。P1-Core-v1 是待验证候选，尚未冻结为正式实验 Prompt。

## 调用链与最小改动

`python -m foodlens.cli` → `commands.add_commands` 注册 `qwen-predict/qwen-pair` → `commands.qwen_predict/qwen_pair` → `qwen_training.qwen_predict_file` → `qwen.generate_qwen(instruction=完整文本)` → `extensions.qwen_messages`。`generate_qwen` 已有 instruction 参数，因此没有修改其模型加载、图片处理、生成或解析代码。

训练链为 `qwen-train` → `run_qwen_training` → `QwenCollator` → `qwen_messages`，训练期间的验证生成也仍走原默认指令。本次不增加训练 Prompt 参数，不修改训练配置、数据或 LoRA 权重。

| 文件 | 修改原因 / 核心差异 |
| --- | --- |
| foodlens/extensions.py | 保留原 P0 常量字节文本；增加稳定 ID 查询函数，P1 以两个换行追加用户指定三段文本；默认 P0，无 Prompt 哈希要求 |
| foodlens/qwen_training.py | 仅推理函数新增 keyword-only `prompt_id="P0", split=None`；传递 instruction；补齐 protocol；独占创建文件以拒绝覆盖 |
| foodlens/commands.py | 两个推理 CLI 增加 `--prompt-id`、`--split`；旧 Namespace 缺新字段也回退 P0；配对目录必须全新 |
| foodlens/metrics.py | 在同一 evaluate_records 内增加空/全零/遗漏/幻觉率，已有指标数值和失败处理不变 |
| scripts/prepare_prompt_validation.py | 只读 Validation 和 adapter 元数据，生成四组共用的 RGB manifest、图片哈希、完整配置和 Prompt 文本；不执行推理 |
| tests/test_prompt_validation.py | mock 验证默认、完整文本传递、Prompt 隔离、不覆盖、旧函数签名、CLI 转发、协议及指标定义 |
| PROMPT_VALIDATION_STAGE1.md | 交付记录、命令与历史 Prompt 单独说明 |
| README.md、IMPLEMENTATION_STATUS.md | 追加本阶段入口和验证状态，保留已有未提交内容 |

核心接口：

```python
get_nutrition_prompt()  # 原文 P0
get_nutrition_prompt("P1-Core-v1")  # P0 + "\n\n" + 候选补充文本
qwen_predict_file(config, manifest, data_root, out, adapter=None,
                  *, prompt_id="P0", split=None)
# 内部：generate_qwen(..., instruction=get_nutrition_prompt(prompt_id))
```

## Protocol 与兼容性

保留历史旁文件命名 `<预测文件名>.protocol.json`，例如 `predictions.jsonl.protocol.json`。保存 prompt_id、完整 prompt_text、候选状态、model_id/model_revision/processor_revision、完整 qwen_config、adapter 加载标记、请求标识与解析后的实际绝对路径、dataset_split、manifest 路径和哈希、Processor 指纹、实际显式生成参数（包括 EOS/PAD）、运行环境。协议在逐样本生成前保存，中断时仍保留协议及已写预测。历史协议不回填、不覆盖。

旧五个位置参数调用保持兼容；省略 Prompt 仍为原 P0。旧 RGB manifest 不含 split，未声明时 dataset_split 为 null，不能从图像文件名推定；本次四组均明确 `--split val`。该参数是来源声明，不把 GT 带入模型；准备脚本另外校验所有输入行 split=val。

有意改变：重复输出文件或旁协议立即报 FileExistsError；qwen-pair 已存在的输出目录也拒绝。历史失败/中断目录需保留并改用新目录，不能通过原命令覆盖重跑。Prompt 更长可能触发原有 max_length 检查；未做真实模型验证，不能声称 P1 有效果。现有 adapter 的完整配置及 Processor 指纹严格校验继续生效。

## 已执行的准备

工作目录 `FoodLens/foodlens_engineering/`，解释器 `python`。只运行了准备脚本，没有执行以下四组推理命令。

```bash
python -m scripts.prepare_prompt_validation \
  --annotations ../data/annotations/val.jsonl --data-root ../data \
  --adapter artifacts/required-20261125-accelerated/qwen-lora/trainer/best.json \
  --out artifacts/prompt-validation-20261201-stage1/prepared
```

实际 414 张 Validation 图片；标注 SHA256 为 `d0ea314b21c6d97dd3a592f444ac9143024cc91a131facc9343bf42bea086ccc`，与 data/sources.json 一致。RGB manifest SHA256 为 `0ff20634dda9a31e20942845fa798b2e109e645bde2eee6abe0f7711221930d9`。推理 manifest 每行仅有 id/image，不含 target、target_text、metadata。准备锁保留顺序和逐图片字节哈希，四组必须引用同一文件及原图片。

既有 best.json 指向 `checkpoint-441`。准备配置直接复制该 checkpoint/protocol.json 中的 qwen_config，包含本机已准备模型路径；本机路径只在忽略的 artifacts 内。模型/Processor revision 均为 `ebb281ec70b05090aa6165b016eac8ec08e71b17`。不读取历史预测或测试集 GT 决定本候选文本。

## 四组推理命令（待用户确认，尚未运行）

从工程目录执行。`python` 应使用已配好的上述环境。第一次准备后不重复运行 prepare 到同一目录；重做准备须更换整个实验目录。

```bash
set -e
study=artifacts/prompt-validation-20261201-stage1
qconfig="$study/prepared/qwen.json"
manifest="$study/prepared/validation_rgb.jsonl"
adapter=artifacts/required-20261125-accelerated/qwen-lora/trainer/checkpoint-441

# Original Qwen + P0；省略 --prompt-id 与此等价
python -m foodlens.cli qwen-predict --qwen-config "$qconfig" --manifest "$manifest" --data-root ../data --split val --prompt-id P0 --out "$study/original-P0/predictions.jsonl"
# Original Qwen + P1-Core-v1
python -m foodlens.cli qwen-predict --qwen-config "$qconfig" --manifest "$manifest" --data-root ../data --split val --prompt-id P1-Core-v1 --out "$study/original-P1-Core-v1/predictions.jsonl"
# Existing LoRA + P0
python -m foodlens.cli qwen-predict --qwen-config "$qconfig" --manifest "$manifest" --data-root ../data --split val --adapter "$adapter" --prompt-id P0 --out "$study/lora-P0/predictions.jsonl"
# Existing LoRA + P1-Core-v1
python -m foodlens.cli qwen-predict --qwen-config "$qconfig" --manifest "$manifest" --data-root ../data --split val --adapter "$adapter" --prompt-id P1-Core-v1 --out "$study/lora-P1-Core-v1/predictions.jsonl"

# 同一实现评价全部四组；保护既有 metrics 文件
for cell in original-P0 original-P1-Core-v1 lora-P0 lora-P1-Core-v1; do
  test ! -e "$study/$cell/metrics.json"
  python -m foodlens.cli evaluate --annotations ../data/annotations/val.jsonl --predictions "$study/$cell/predictions.jsonl" --out "$study/$cell/metrics.json"
done
```

所有组复用相同 qconfig，Greedy 固定 `do_sample=False, num_beams=1, use_cache=True, max_new_tokens=512`，图像像素范围、精度、长度、seed 等不改。不使用会启动训练的全量 run_experiments 入口。

目录规划（prepared 已生成，四个 cell 尚未生成）：

```text
artifacts/prompt-validation-20261201-stage1/
  prepared/
    validation_rgb.jsonl
    qwen.json
    experiment.json                 # 完整 P0/P1、图片哈希、adapter、数据锁
  original-P0/                       # 其余三个 cell 同结构
    predictions.jsonl
    predictions.jsonl.protocol.json
    metrics.json
  original-P1-Core-v1/
  lora-P0/
  lora-P1-Core-v1/
```

## 统一评价口径

四组均使用 `foodlens.metrics.evaluate_records`，不按成功样本筛选。食材名称沿用 normalize_name 与 canonical_items，无新增宽泛类别或语义同义词映射。

| 要求 | 输出字段 / 定义 |
| --- | --- |
| Micro-F1 | name_micro_f1 |
| Sample-averaged Macro-F1 | name_macro_f1；逐样本 F1 均值，空/空为 1 |
| Precision / Recall | name_micro_precision / name_micro_recall |
| 总重量、热量、蛋白质、脂肪、碳水 MAE | totals 中五字段的 mae；全部验证样本为分母 |
| JSON 合法率 | json_valid_rate（纯语法）；另保留 schema_valid_rate |
| 空记录率 | Schema 合法且 items=[] 的记录数 / 全部样本 |
| 全零记录率 | Schema 合法且五个整餐数值及所有食材重量均为 0 的记录数 / 全部样本 |
| 食材遗漏率 | FN/(TP+FN)，没有 GT 食材时为 0 |
| 食材幻觉率 | FP/(TP+FP)，没有预测食材时为 0；是相对标注的名称不匹配代理，不能当作人工判定图像中不存在 |

缺失/不可解析预测保留为食材空集和数值零向量；Schema 错误保留可读合法数值/名称，沿用旧处理。解析失败不计作“模型返回空记录”或“模型返回全零记录”；另报 parse_failed/schema_failed/inference_failed。故低空记录率本身不代表效果好，必须连同失败率查看。

## 单元测试

2026-12-01，在 Linux/Python 3.12 环境运行，无模型加载：

```bash
python -m unittest discover -s tests -p test_prompt_validation.py -v
python -m unittest discover -s tests -p test_qwen_round3.py -k JSONProtocolTests -v
python -m unittest discover -s tests -p test_run_experiments.py -v
```

分别 6/6、4/4、11/11 通过，共 21 项。CLI qwen-predict --help 通过。没有运行包含 tiny Qwen 训练或真实模型加载的测试，也未运行 GPU 推理。首次新增测试的 CLI mock 缺文件哈希模拟，补齐后复跑通过。

## 历史 E3b Prompt（单独报告，不纳入本次注册表）

找到完整原文：`../../reports/final_qwen_diagnosis_2026-11-29/evidence/prompts.json` 的 E3b 字段；并核对 `evidence/runner_executed_E3b.py` 的 PROMPT_B 和 `evidence/E3b/actual_inputs/dish_1558639440.prompt.txt` 实际输入一致。已确认其 E3b 身份；未据此断言历史项目曾正式将其冻结命名为 P1。

```text
Inspect this RGB meal image and identify the visible food ingredients. Return exactly one JSON object with items (each with name and weight_g), total_weight_g, total_calories_kcal, protein_g, fat_g, carbohydrate_g. Use finite nonnegative numbers, grams except kcal for calories, and no extra fields. If food is visible, identify at least one visible food ingredient. Do not use an empty items array to avoid prediction. Do not replace predictions with all-zero numbers. If a precise ingredient cannot be determined, use a broader food category. Estimate weight and nutrition conservatively. Do not invent invisible ingredients to satisfy the nonempty requirement.
```

该历史文本重写任务指令，额外引入宽泛类别、保守估计和至少一个食材要求；本候选只在原 P0 后追加本次用户提供三段文字，未自动采用历史干预。没有读取该历史实验预测或 Ground Truth 调整 Prompt。
