# FoodLens

**从食物描述到单图膳食分量估计** · 北京邮电大学《神经网络与深度学习》课程设计

**12 月 29 日答辩稿**　[28 页 PPT 与备注](docs/report/final/defense-20261229/FoodLens-S3.pptx) · [逐页证据与插图](docs/report/final/defense-20261229/README.md) · [补充实验与离线核验](docs/experiments/20261228/README.md) · [任务二实验工作簿](docs/experiments/20261228/s3/FoodLens-S3.xlsx)

新版答辩稿采用新重排和 S3 双分支系统。4,938 张描述测试图的 CIDEr-D 为 1.05454，506 张膳食测试图的食材 Micro F1 为 71.77%，热量 MAE 为 38.79 kcal。下方正式报告和原版幻灯片保留 12 月 23 日的口径。

**组员接手**　[12 月 25 日两轮实验、复核命令与分工建议](docs/experiments/4090d-20261225/README.md) · [23 页模型逐幕拆解](docs/report/final/model-walkthrough/FoodLens-Architecture.pdf) · [图册源文件与答辩提示](docs/report/final/model-walkthrough/README.md)

12 月 25 日的营养改进只在验证集上评估。12 月 28 日另行冻结 S3 进行测试，结果见[与原系统的配对比较](docs/experiments/20261228/s3/README.md)。

[结题报告](docs/report/final/FoodLens.md) · [论文 PDF](docs/report/final/FoodLens.pdf) · [原版答辩幻灯片](docs/report/final/slides/FoodLens-Story.pdf) · [五页图册](docs/report/final/FoodLens-Figures.pdf) · [实验记录](docs/experiments/README.md) · [工程复现](foodlens_engineering/README.md)

模型能写出牛肉饭里有胡萝卜丝。如果给一盘花椰菜再加一份胡萝卜，它能估准多了多少热量吗？

![食物描述与膳食估量使用两套数据。相邻训练记录的整餐热量从 39.5 变为 98.5 千卡。](docs/report/final/figures/teaser.png)

示例中的 **59.0 千卡** 来自两条训练标注相减。在 30 对仅新增胡萝卜的记录中，新增克重从 14.0 到 147.9 克。只识别出名称，仍然难以区分分量。

## 训练时比较两餐，推理时只看一张图

我们从 2,338 条训练记录中筛出 1,159 对相邻记录。前一餐的食材名与克重全部保留，后一餐新增食材且总重增加。两张图共用总量预测器，在每张图的监督之外，再约束两次预测的差。配对依据是标注关系，无法保证两张照片拍的是同一只盘子。

![QuantityNet 的单图预测、共享参数与差值损失](docs/report/final/figures/quantitynet.png)

固定图对、视角与训练顺序后，两组种子的单图热量 MSE 分别下降 **7.41%** 和 **3.20%**。在 239 对验证记录上，热量增量 MAE 分别下降 **1.39** 和 **0.72 kcal**。两项比较的第二组区间均包含零。验证集中没有只新增胡萝卜的图对。[方法与消融](docs/report/final/evidence/method.md) · [逐对误差图](docs/report/final/figures/validation.pdf) · [增量复算](docs/report/final/evidence/increments/README.md)

## 完整系统的正式测试

| 任务及样本数 | 指标 | 上一版 | 本轮 | 本轮减上一版的 95% 配对区间 |
| --- | --- | ---: | ---: | ---: |
| 图像描述 · 4,938 | CIDEr-D ↑ | 0.98462 | **1.03945** | [+0.03978, +0.06957] |
| 膳食预测 · 506 | 食材 Micro F1 ↑ | 71.86% | 72.32% | [−0.47, +1.34] 个百分点 |
| 膳食预测 · 506 | 整餐重量 MAE ↓ | 26.16 g | **24.68 g** | [−2.56, −0.41] g |
| 膳食预测 · 506 | 热量 MAE ↓ | 39.65 kcal | 38.24 kcal | [−3.07, +0.20] kcal |

两版系统使用同一批测试图。描述和重量的区间支持改善，食材 F1 和热量的区间包含零。完整系统同时调整了视觉特征、生成、重排与分支融合，单项方法的贡献应看受控消融。[正式结果与全部指标](docs/experiments/loop-test-20261223/README.md) · [验证集选型](docs/experiments/validation-20261223/README.md)

## 快速复核

从仓库根目录运行。第一条只需 Python 3.12，第二条另需 NumPy。两者都能在没有模型权重和课程数据的检出中运行。

~~~bash
python -X utf8 docs/report/final/evidence/verify.py
python -X utf8 docs/report/final/evidence/increments/verify.py
~~~

第一条核对归档汇总、报告表格和版本指纹。第二条从 414 张验证图的残差复算增量误差，并按 113 条连续链重采样。若要重做训练和推理，请按[数据说明](data/README.md)准备输入，查看[实验索引](docs/experiments/README.md)列出的依赖。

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

工程输出位于 `foodlens_engineering/artifacts/`，整理检查位于 `outputs/`，均默认不提交。干净检出不含历史训练产物。部分复测需另取上游缓存、权重与归档预测。

## 课程范围与运行平台

- 任务一：至少新实现两种指定结构，使用至少三种指定指标；当前方案为 A/B 与 BLEU-4、METEOR、ROUGE-L、CIDEr-D。
- 任务二：比较任务一模型适配与微调多模态模型，报告文本指标、F1 和 MSE；MAE、结构有效率等作为补充。
- 选做三选二：项目选择 SCST 与 Judge，结果见[实验索引](docs/experiments/README.md)。
- 中期需要原型；结题报告使用 Notebook/Markdown，另交幻灯片或 2—5 分钟演示视频。课程未强制 Web 界面。当前完整开题报告为 29 页，后续模型实现变化由工程文档和结题报告跟踪；不回写已经提交的开题 PDF。

正式开发、训练和完整实验以 **Linux GPU 服务器为主**，三位组员的 **Windows 本机用于轻量测试**。数据统一位于项目根 `data/`，任务二由组员从教学云平台自行下载并按数据说明归档。第五章约 300 元是早期估算，不作为实施预算上限；实验按课程要求和实际硬件推进。

## Python 环境与验证

Python 基线为 3.12。跨平台 CPU 检查及资源到位后的命令见[工程 README](foodlens_engineering/README.md#环境及无数据验收)。训练代码支持 CUDA/混合精度，历史 GPU 记录见[实验索引](docs/experiments/README.md)。正式 CUDA 环境需单独配置。

下面是已验证的 Windows PowerShell/CPU 小测试入口。先确认 `python --version` 为 3.12.x；如果系统有多个 Python，应改用正确的 3.12 解释器。命令从项目根目录开始，已有 `.venv` 时无需重复创建：

```powershell
Set-Location foodlens_engineering
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-lock-test-cpu.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_baseline.py -k ModelTests -v
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_engineering.py -v
```

这两组测试使用合成输入。Windows 请保留 `-p` 指定的文件名，避免测试发现阶段导入使用 Linux `fcntl` 文件锁的调度模块。若创建环境时缺少 pip，可按[工程环境说明](foodlens_engineering/README.md#环境及无数据验收)配置。

完整测试在 Linux 上运行。按[数据说明](data/README.md)准备真实课程标注和图片，确认 Java METEOR 可用。激活环境后在 `foodlens_engineering/` 执行以下命令。

~~~bash
python -m unittest discover -s tests -v
~~~

更多 smoke、预测和评价命令见 [工程 README](foodlens_engineering/README.md)，当前实现边界见 [IMPLEMENTATION_STATUS.md](foodlens_engineering/IMPLEMENTATION_STATUS.md)。

## 构建报告

在 Windows 上安装包含中文支持的 TeX Live，将 XeLaTeX 加入 PATH 或设置 `TEX_BIN`。从仓库根目录运行以下命令。

~~~powershell
& .\docs\report\final\build.ps1
~~~

预览文件位于 `docs/report/final/build/FoodLens.pdf`。正式发布、图稿编辑及早期报告编译见[结题工程](docs/report/final/README.md)和[各阶段报告](docs/report/README.md)。

## 协作

协作前先读 [AGENTS.md](AGENTS.md)。分支、PR、数据与产物管理约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。本地整理的迁移映射见 [docs/REORGANIZATION.md](docs/REORGANIZATION.md)。
