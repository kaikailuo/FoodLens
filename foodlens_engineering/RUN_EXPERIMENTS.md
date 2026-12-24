# 正式串行实验入口

`scripts/run_experiments.py` 仅依赖 Python 标准库，调用已有 FoodLens CLI。正式执行前先 source 已验收环境的 activate.sh；不安装依赖、下载权重或调用 Judge。所有命令在工程目录执行，支持从其他目录启动脚本。

```bash
python scripts/run_experiments.py core --dry-run \
  --output-root artifacts/formal-seed42 --seed 42 \
  --qwen-config /path/to/accepted-qwen-config.json
```

`--dry-run` 输出包含完整参数、配置、阶段、依赖和输出路径的 JSON，不写文件、不启动子进程。输出根目录必须指定。正式配置来自原 `configs/train_*.json`，仅允许用 `--seed` 覆盖种子；Qwen 的训练及推理配置都同步该种子。已验收的本地 Qwen 配置应通过 `--qwen-config` 传入，保持固定 revision、BF16 LoRA、像素/长度和注入配置。默认 `configs/qwen.json` 用于一般环境，不代替部署现场配置。

| 名称 | 内容 / 前置依赖 |
|---|---|
| caption-a | 原 Caption A 正式训练、best.pt 全测试推理、四指标 |
| caption-b | 原 Caption B 正式训练及测试 |
| caption-b-global | 原 B-global 正式训练及测试 |
| hybrid-transfer | 正式 A best.pt 视觉迁移，原 Hybrid V2 配置及测试 |
| hybrid-imagenet | 同一 Hybrid V2 配置，从 ImageNet 初始化及测试 |
| qwen-lora | 原 micro batch 1、累积 16、3 epoch LoRA；用 trainer/best.json 全测试 |
| qwen-pair | 依赖 qwen-lora；原模型与 trainer/best.json 指定适配器同协议配对、分别评价 |
| ce-continue | 正式 A best.pt 初始化；原固定更新预算 CE 对照及测试 |
| scst | 依赖正式 A 和 ce-continue；仅完整 Train 拟合 DF、SCST 及测试 |
| caption-cache | 依赖 A/B/B-global；复用正式 best.pt，完整 Test 开启缓存推理、评价并比较逐样本输出 |

`caption-cache` 不重训模型，记录完整测试推理耗时；不运行合成图像延迟基准。任何缓存输出差异均报错，保留失败、EOS 和截断记录。

预设：`task1` 为 A/B/B-global/CE/SCST/cache；`task2` 为 Hybrid Transfer/ImageNet/Qwen LoRA/Pair（自动加入 A）；`core` 为 A/B/Hybrid Transfer/Qwen LoRA/Pair；`all` 包含全部十项。可一次指定多个名称，依赖自动补齐去重；SCST 先完成 CE 对照。core 顺序：

```text
caption-a: train → test-predict → test-evaluate
caption-b: train → test-predict → test-evaluate
hybrid-transfer [caption-a]: train → test-predict → test-evaluate
qwen-lora: train → test-predict → test-evaluate
qwen-pair [qwen-lora]: test-pair → original-evaluate → finetuned-evaluate
```

所有选模都在 Validation 上，测试不参与选模；推理自动生成且只读取 `{id, image}` 清单，没有样本数量截断。评价使用原四指标，任务二同时保留结构指标；调用既有 CLI 保留全样本分母、失败和截断。

## 接续现有 A

独立启动 A 的目录需具有 `train_status.json`（running/completed/failed、PID、退出码、耗时）、`provenance/config.json`、`source_hashes.json`、`data_hashes.json` 以及实际 `best.pt/last.pt`。本次正式 A 已具备这些产物。

```bash
python scripts/run_experiments.py core \
  --output-root artifacts/formal-seed42 \
  --caption-a-dir /path/to/existing-formal-caption-a \
  --qwen-config /path/to/accepted-qwen-config.json \
  --seed 42 --resume --wait-caption-a
```

这是执行命令，会在 A 结束后继续其他长期训练；dry-run 时追加 `--dry-run`。`--wait-caption-a` 只用 CPU 等待已有 A 结束，然后获取同一单卡锁；A 失败时不自动开始依赖实验。使用 `--resume` 明确恢复失败任务；没有已保存 checkpoint 的中断训练会拒绝覆盖，需保留旧目录并另选新根目录。已完成 A 会核对原配置、源码、数据哈希，接续其测试阶段，不重训。

共用锁为工程 `artifacts/.experiments.gpu.lock`，不同输出根目录的入口实例也不能同时占卡；锁忙时直接报错。入口子进程继承锁，父进程异常退出时也不能重叠启动。外部手工 CLI 不自动获取此锁，应统一使用本入口，或像本次 A 启动器一样持锁运行。未使用 `--wait-caption-a` 时，遇到正在运行的 A 立即拒绝执行。

## 恢复、证据及汇总

完成实验默认核对产物哈希后跳过，无需单独 skip 参数；未完成阶段必须显式 `--resume`。原生模型从 `last.pt` 的已完成 epoch 边界恢复，Qwen 从 `trainer/last.json` 指向的 Trainer checkpoint 恢复。恢复时移除初始化参数，避免与 resume 冲突。中断 epoch 的日志仍保留，实际更新数以最后已完成 epoch 的 `epochs.jsonl` 记录为准。

CE/SCST 原配置均为 10 epoch、最多 100 update/epoch、patience 11，当前完整 Train 足以提供每 epoch 100 次更新。入口在训练后核对实际更新数为 1000，SCST 还必须等于 CE 的实际更新数；不符即失败并停止。初始化均指向同一正式 A best.pt。

每项控制文件保存在 `OUTPUT_ROOT/.runner/NAME/`：实际配置、数据清单/冻结锁/逐图哈希清单文件的 SHA256、源码各文件哈希、Git HEAD/分支/补丁、源码压缩包和运行状态。数据哈希复用冻结清单，不重复读取/审计全部图像。模型 CLI 的 run.json 另记录实际运行环境、模型/Processor revision、选择协议、训练统计和 checkpoint 信息。每阶段在 attempts 目录持久化命令、输入 checkpoint 哈希、PID、开始时间、日志、退出码及耗时。失败重试前归档已有推理/评价产物，训练器按原生原子保存协议维护 best/last。

运行中及结束后 `summary.json` / `summary.csv` 汇总状态、指标、checkpoint 路径和训练/测试耗时；同根目录前次运行的实验也会保留。训练耗时包括训练器自身 Validation；测试耗时包含完整推理与评价。单个阶段失败即停止整个队列，后续依赖在摘要标为 blocked。没有自动重试、指标降级或错误静默跳过。

CPU 验证：

```bash
python -m unittest discover -s tests -p test_run_experiments.py -v
```

无需 GPU 或加载权重。正式执行前可检查 `core`/`all` dry-run 的完整 CLI 参数。
