# Original Qwen 空输出诊断（2026-11-29）

结论：506 例中 **428 例（84.58498%）原始 decoded raw 已是合法的空食材、五项全零 JSON**。已定位直接发生环节为模型生成输出；未发现解析、后处理或失败兜底将正常内容改空的证据。模型为什么偏向这一输出，仍未证实。

## 全集统计与定义


|统计项|数量 / 506|比例|
|---|---|---|
|items_empty|428|84.58498%|
|nonempty_items_all_weights_zero|0|0.00000%|
|all_weights_zero_vacuous|428|84.58498%|
|four_nutrients_zero|428|84.58498%|
|all_five_totals_zero|428|84.58498%|
|valid_json_empty_content|428|84.58498%|
|raw_nonempty_parsed_empty|0|0.00000%|
|parse_failed|0|0.00000%|
|schema_failed|0|0.00000%|
|inference_failed|0|0.00000%|
|truncated|0|0.00000%|
|raw_empty|0|0.00000%|
|eos_present|506|100.00000%|


`all_weights_zero_vacuous` 包含空列表的逻辑真值，428 例不代表模型生成了重量为零的食材；有食材且全部重量为零为 0。four_nutrients_zero 包含热量、蛋白、脂肪、碳水；五字段再加入总重量。JSON 内容为空定义为 items=[] 且全部五字段恰为零，不等于空字符串或 `{}`。正常的非空 raw 空食材 JSON 不记作“解析丢失”：raw_nonempty_parsed_empty 只统计解析失败或解析为 `{}`。逐例证据见 original_qwen_per_sample.csv 和原始 original.jsonl。

A：428 例符合模型直接生成空 JSON。B：0 例发现正常内容在严格解析后丢失。C：0 例发现后处理改成空记录。D：0 例 inference_failed 兜底。另 78 例有食材。全部 506 例 raw 非空、有 EOS、未截断、Schema 合法。该判断针对已保存 raw/token IDs 和运行快照，未重新解码 base tokenizer 或重新推理。

## 实际 Prompt 与调用链

runner/status.json 的 test-pair 命令 → foodlens.commands.qwen_pair → qwen_training.qwen_predict_file（original 的 adapter=None）→ QwenDataset → generate_qwen → extensions.qwen_messages。使用 source_files/snapshot/qwen-pair 中快照，不以未调用的旧配置为依据。实际 CLI 参数全量保存在 source_files/runner/qwen-pair/status.json。

System Prompt：调用端未提供 system 消息；无 tools，已找到的匹配 chat_template 也不自动注入 system。User Prompt：

```text
Describe this RGB meal as one JSON object with items (name, weight_g), total_weight_g, total_calories_kcal, protein_g, fat_g, carbohydrate_g. All numeric values must be finite and nonnegative; units are grams except calories in kcal. Return no extra fields.
```

消息结构：`[{role: "user", content: [{type:"image", image:<PIL RGB>}, {type:"text", text:<上述固定指令>}]}]`。无 few-shot；无训练 target、答案或 metadata 输入。apply_chat_template(tokenize=True, add_generation_prompt=True, padding=True, truncation=False) 组织视觉 token 和 user 文本，然后 assistant 起始。完整 Jinja 原件位于 source_files/processor_checkpoint441/chat_template.jinja。该文件来自 LoRA checkpoint-441，但 SHA256 与 Original 实际 protocol 的 template hash 完全相同；image processor 文件也与 Original signature 完全相同，见 verification.json。未保存每张图的最终展开 Prompt/token IDs，不能把示意结构称逐例捕获。

Prompt 与 Schema 字段名称一致；Schema 允许 items=[] 和零数值，Prompt 也没有要求至少一项食材。这解释了空记录为何仍为合法结构，尚不能证明它是模型生成空内容的根本原因。

## 图像输入处理

manifest 每行严格只允许 id/image；通过同一行 ID 将图像路径与输出连接。safe_image_path 防止绝对路径和越界；PIL Image.open 后 convert("RGB")，生成端检查 RGB PIL，image 放入 user 消息，经 Processor 产生 pixel_values/image_grid_thw，model_inputs 白名单保留并搬到 model.device，再传 model.generate。代码没有额外手动 Resize/Crop。

配置：Qwen2VLImageProcessorFast，min_pixels=3136，max_pixels=200704；do_resize=true，resample=3，patch_size=16，temporal_patch_size=2，merge_size=2，do_convert_rgb/rescale/normalize=true；scale=1/255，mean/std=[0.5,0.5,0.5]；crop_size=null、do_center_crop=null。原配置 size 字段与显式 min/max 同时存在，完整原件随包保留；具体逐图重采样后的尺寸和视觉网格没有日志，不能仅凭配置断言已按预期分辨率执行。

本次本地核对 506 个 manifest ID/路径与 GT，成功打开 506 张图，异常 0；详见 verification.json。这只验证本地副本，不证明服务器运行时读取到相同像素。正式记录中 inference_failed=0，没有记录图片打开失败；没有逐例 pixel_values 或 image_grid_thw 捕获，无法独立证明当时视觉张量非空、内容正确或模型有效使用视觉。

## 实际推理配置

```json
{
  "model_id": "/root/autodl-tmp/models/Qwen3-VL-4B-Instruct",
  "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
  "processor_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
  "processor_use_fast": true,
  "local_files_only": true,
  "device": "cuda",
  "precision": "bf16",
  "quantization": "none",
  "min_pixels": 3136,
  "max_pixels": 200704,
  "max_length": 4096,
  "max_new_tokens": 512,
  "r": 8,
  "alpha": 16,
  "dropout": 0.05,
  "gradient_checkpointing": true,
  "seed": 42
}
```

Original 无 adapter；权重来自记录中的服务器本地 Qwen3-VL-4B-Instruct 目录，revision 与 processor_revision 如上。本地目录加载不等于验证文件与 HF commit 相同；base 权重分片哈希及原始 generation_config.json 未随包导出。

代码显式生成参数：max_new_tokens=512、do_sample=false、num_beams=1、use_cache=true、eos_token_id=<|im_end|>、pad_token_id=processor tokenizer 值；左侧 padding，仅取输入宽度之后的生成 token。Batch Size=1（逐样本 [sample.image]）。未显式设置 temperature/top_p/top_k；实际数值无法从现有 base 配置核实。command.log 警告这些采样参数在当前模式可能被忽略，不能编造为 temperature=0 或 top_p=1。

环境来自正式 protocol：Linux、Python 3.12.3、Transformers 4.57.1、Torch 2.8.0+cu128、RTX 5090，BF16，非量化，SDPA，local_files_only=true。Git revision=31ecfc9153b7a51f64ce4160a3d2954deb4144e9，tracked diff/source hash 见 protocol 和 runner identity。

## 返回值、解析和评价

model.generate → 去掉输入 token 前缀 → batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=False) → 保存 raw、raw_token_ids、eos、truncated。parse_qwen_prediction 用 strict_loads 完整 JSON 解析并 validate_record，仅添加 status/schema_errors；没有正则抽取、截断 JSON、字段修复或空记录覆盖。strict_loads 拒绝重复 key 和非有限数值。raw 保留原样。

qwen_predict_file 捕获 OSError/RuntimeError/ValueError 时输出 raw=""、status="inference_failed"、error_type，不创建合法的全零 JSON。本次没有这样的行。评价器再次严格解析 raw；不可解析时局部 record={}，食材为空、缺失数值按 0 参与全分母，但这不会改写预测文件。本次全部可解析，因此没有触发该路径。raw 原件中的 428 个 []/零值已早于评价存在。

## 已发现与仍需确认

已发现：全测试集空 JSON 比例高；结构合法率 100% 不代表有内容；不是前次 20 例抽样造成的假象。未发现解析丢内容、异常转空或失败默认记录导致这些 428 例。

需要服务器原始环境或补充服务器导出材料：base 权重/Processor/tokenizer/generation_config 的真实文件及哈希、逐图视觉张量和网格、渲染后完整输入、运行时警告与模型视觉响应。若要确定空生成根因，需另行授权在冻结条件下做受控图像/Prompt 对照及复现；本次未进行。模型权重是否与声称 revision 一致、实际像素处理是否符合预期、模型是否依赖视觉及 Prompt 是否诱发空输出均不能从现有输出单独判定。

不需服务器即可补全：安装 Java 后离线复算 METEOR；使用本包已有预测/GT 重做食材与数值审计。所有待确认问题仅在本次诊断中作为证据限制描述，未改变工程约定。
