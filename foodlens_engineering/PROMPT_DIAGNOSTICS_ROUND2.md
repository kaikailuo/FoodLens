# 第二轮 Prompt 诊断接口与冻结范围

推理 CLI 沿用 `qwen-predict --prompt-id <ID>`。默认仍是 P0，训练链及 QwenCollator 不增加候选 Prompt 参数。

| ID | 文本定义 |
| --- | --- |
| P0 | 原始固定指令，不变 |
| P1-Core-v1 | 原候选，不变 |
| P2-Completion | P0 后追加用户指定的任务完成及空输出约束 |
| P3-Granularity | 完整 P1 后追加用户指定的宽泛类别粒度条件 |
| P4-E3b | 原历史 E3b 全文，整体替换，非追加 P0 |

全文与稳定 ID 查询在 `foodlens/extensions.py`。P4 来源为本机历史 evidence/prompts.json，已核对第一阶段交付及历史 actual_inputs；嵌入常量以免正常推理依赖个人历史目录。P4 字段/单位在文本层面兼容正式 Schema，但真实输出仍严格校验，不因宽泛类别或格式错误放宽评分。

第一阶段 `scripts.prepare_prompt_validation` 继续只准备 P0/P1 四组，避免新诊断 ID 意外扩展旧 LoRA 配对设计。第二轮仅运行 Original，不自动加载 LoRA。

CPU 回归，从工程目录运行：

```bash
python -m unittest discover -s tests -p 'test_prompt*.py' -v
python -m unittest discover -s tests -p test_qwen_round3.py -k JSONProtocolTests -v
```

第二轮完整本地产物位于 `artifacts/prompt-diagnostics-round2/run-20261201T162853Z/`，包括冻结全文/规则、性能测试、三候选同48张、P2完整414张/新增366张、配对Bootstrap、上一轮转移与交互分析及 REPORT.md。该目录默认 Git 忽略，交接时需单独提供实验产物，不能把本机历史数据当作代码运行依赖。

本轮并行度1/2/3在固定六次预测上输出完全一致，实测选择3；batch=2不能保持有效Token/JSON/指标一致，故正式实验保持原逐图片API。未修改模型加载、Processor、精度、图片、生成配置、Schema、精确匹配评价或训练流程。

48张采用用户预定义操作性阈值筛选；P2/P3通过，P4因Schema合法率不足被淘汰，仅P2自动扩展。P2保留为Original后续研究主候选，P0默认不变。完整414含开发性48张，剩余366仍是Validation，不是独立Test。未启动LoRA对照/训练、Test或其他实验。
