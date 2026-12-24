# FoodLens

深度学习课程项目：食物图像描述生成，以及食材、重量与整餐营养信息的结构化预测。

目前已接通 Caption A/B/B-global、Hybrid、Qwen3-VL LoRA、SCST 与 Judge 的训练、推理和评价入口。早期 Windows CPU 合成测试用于验证工程流程，模型效果与 GPU 运行记录见[中期实验依据](docs/experiments/midterm-20261202/README.md)和[结题报告](docs/report/final/README.md)。结题实验使用的服务器代码版本、推理配置和验证集复算方法见[实验依据](docs/report/final/evidence/method.md)。

2026-11-24 Qwen 已迁移到 HF Trainer，并统一完整 JSON 文本评价，见[第三轮整改记录](foodlens_engineering/QWEN_ROUND3.md)。2026-11-23 自主任务二已切换为 [Hybrid V2 类别级 Transformer](foodlens_engineering/HYBRID_V2.md)，验证范围与兼容性见[实现状态](foodlens_engineering/IMPLEMENTATION_STATUS.md)。

**给同学和 agent：** 先读 [AGENTS.md](AGENTS.md)，再按[工程 README](foodlens_engineering/README.md)复现。统一 CLI 已提供 `train`、`predict`、`evaluate-caption`、`qwen-train`、`qwen-pair` 和 Judge/人评工具，保留旧 smoke。复现不需要原作者的虚拟环境、历史产物或本地 `.agents/` 技能。

## 目录与入口

| 路径 | 内容 |
| --- | --- |
| [课程原始要求](docs/COURSE_REQUIREMENTS.md) | 用户提供的教师材料整理稿：任务、指标、分组、阶段交付及日期说明 |
| [foodlens_engineering/](foodlens_engineering/README.md) | Python 代码、配置、测试、依赖及运行说明 |
| [docs/report/](docs/report/README.md) | 最终报告源文件、必要图片及参考文献 |
| [research_proposal.pdf](docs/report/proposal/research_proposal.pdf) | 完整开题报告（29 页，含封面、目录、第一至九部分及参考文献） |
| [中期报告 V2](docs/report/midterm/foodlens_midterm_v2.pdf) | 书面中期报告完善稿；[LaTeX 工程](docs/report/midterm/README.md)与[绘图交接](docs/report/midterm/FIGURE_HANDOFF.md) |
| [结题报告](docs/report/final/FoodLens.md) | [报告 PDF](docs/report/final/FoodLens.pdf) · [差值监督图册](docs/report/final/FoodLens-Figures.pdf) · [答辩 PPT](docs/report/final/slides/FoodLens-Story.pptx) · [讲稿](docs/report/final/slides/Talk.md) · [构建与复算](docs/report/final/README.md) |
| [technical_plan.tex](docs/report/proposal/sections/technical_plan.tex) | 最终第五章技术方案，工程实施依据 |
| [docs/research/](docs/research/) | 成员调研记录、原附件和调研建议 |
| [docs/proposal/](docs/proposal/) | 原始开题材料 |
| [notebooks/](notebooks/README.md) | 课程示例与探索笔记 |
| [data/](data/README.md) | 本地数据；获取和目录约定见说明 |
| outputs/ | 本地结果、检查日志与整理前校验清单，默认不提交 |

工程输出位于 `foodlens_engineering/artifacts/`，整理检查位于 `outputs/`，均默认不提交。干净克隆不包含这些历史文件；工程 README 会生成复现所需的 manifest、checkpoint 和预测。

## 课程范围与运行平台

- 任务一：至少新实现两种指定结构，使用至少三种指定指标；当前方案为 A/B 与 BLEU-4、METEOR、ROUGE-L、CIDEr-D。
- 任务二：比较任务一模型适配与微调多模态模型，报告文本指标、F1 和 MSE；MAE、结构有效率等作为补充。
- 选做三选二：当前方案选择 SCST 和 Judge，两个方向均需交付，先完成必选任务再推进。
- 中期需要原型；结题报告使用 Notebook/Markdown，另交幻灯片或 2—5 分钟演示视频。课程未强制 Web 界面。当前完整开题报告为 29 页，后续模型实现变化由工程文档和结题报告跟踪；不回写已经提交的开题 PDF。

正式开发、训练和完整实验以 **Linux GPU 服务器为主**，三位组员的 **Windows 本机用于轻量测试**。数据统一位于项目根 `data/`，任务二由组员从教学云平台自行下载并按数据说明归档。第五章约 300 元是早期估算，不作为实施预算上限；实验按课程要求和实际硬件推进。

## Python 环境与验证

Python 基线为 3.12。跨平台 CPU 检查及资源到位后的命令见[工程 README](foodlens_engineering/README.md#环境及无数据验收)。训练代码支持 CUDA/混合精度，历史 GPU 记录见中期实验依据；CPU 锁定文件不能用于配置正式 CUDA 环境。

下面是已验证的 Windows PowerShell/CPU 小测试入口。先确认 `python --version` 为 3.12.x；如果系统有多个 Python，应改用正确的 3.12 解释器。命令从项目根目录开始，已有 `.venv` 时无需重复创建：

```powershell
Set-Location foodlens_engineering
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-lock-test-cpu.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v -k ModelTests
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_engineering.py -v
```

以上 `ModelTests` 和新增工程测试不依赖课程数据，也不下载模型权重。每条命令成功后再执行下一条；已有环境缺少 pip 或创建时 ensurepip 失败，按[工程环境说明](foodlens_engineering/README.md#环境及无数据验收)使用外部 pip 管理目标环境。完整测试还包含真实数据检查，需先按[数据说明](data/README.md)准备并校验任务二数据，然后在 `foodlens_engineering/` 执行：

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

更多 smoke、预测和评价命令见 [工程 README](foodlens_engineering/README.md)，当前实现边界见 [IMPLEMENTATION_STATUS.md](foodlens_engineering/IMPLEMENTATION_STATUS.md)。

Linux/CUDA 历史运行与未完成实验见中期实验依据，本次整理未重新验证。Python 工程复现不需要 TeX；报告字体与构建目前仍面向 Windows。

## 构建报告

当前报告使用 Windows 字体集。在 Windows 上安装包含中文支持的 TeX Live，将 `xelatex` 和 `bibtex` 加入 PATH。在项目根目录执行（其他系统需先配置对应字体）：

```powershell
& .\docs\report\proposal\build.ps1
```

也可设置 `$env:TEX_BIN` 为 TeX 可执行文件目录。最终 PDF 位于 `docs/report/proposal/research_proposal.pdf`；正文在 `sections/`，图件在 `figures/`，编译缓存统一写入被 Git 忽略的 `build/`。完整结构见报告目录 README。

中期报告独立构建：`& .\docs\report\midterm\build.ps1`，输出为 `docs/report/midterm/foodlens_midterm_v2.pdf`。各工程的章节、图片和编译缓存均在对应阶段目录内。

## 协作

分支、PR、数据与产物管理约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。本地整理的迁移映射见 [docs/REORGANIZATION.md](docs/REORGANIZATION.md)。
