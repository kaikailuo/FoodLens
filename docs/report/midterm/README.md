# FoodLens 书面中期报告

正文已清理命令清单、内部变量与指标键名、配置表达式及版本哈希，相关方法改用学术表述；精确版本与实现信息沿用实验归档记录。实验数值、公式和引用保持不变。

2026-12-08 补充 LaTeX 文本：第三章加入12月3日完成、12月5日核验的SCST三组对照、日志诊断及统计限制；第六章改为续训机制与融合系数研究计划，并同步摘要和架构图的阶段状态。其余实验仍沿用12月2日证据截止时间。[SCST精简依据](../../experiments/scst-20261203/README.md)随仓库交接。正式PDF已与当前LaTeX源码同步，并完成仅限文风与表达口径的修订；原始实验数据、公式与引用保持不变；随后按要求删除第6.5节“时间安排与成员分工”及其表格。

阅读：[V2 完善稿 PDF](foodlens_midterm_v2.pdf)。主文件：[foodlens_midterm.tex](foodlens_midterm.tex)；正文：[sections/](sections/)；绘图交接：[FIGURE_HANDOFF.md](FIGURE_HANDOFF.md)。2026-12-08将原系统设计与数据评价两章合并，将原可靠性与阶段计划两章合并，形成下面的六章结构。公共输入、统计及评价协议集中说明；Prompt研究按四节展开，报告附录已删除。保留正文图表、公式与实验数值，不重新训练、推理或计算指标。2026-12-06接入的三张PDF架构图及两张原生LaTeX/TikZ流程图保持使用，见[图件来源](figures/architecture/README.md)及[流程图源码](figures/flowcharts/README.md)。

| 章 | 内容 | 源文件 |
| --- | --- | --- |
| 1 | 研究背景与项目目标 | [ch01_background.tex](sections/ch01_background.tex) |
| 2 | 系统设计与实验设置 | [ch02_system_experiments.tex](sections/ch02_system_experiments.tex) |
| 3 | 自主食物图像描述模型 | [ch03_caption.tex](sections/ch03_caption.tex) |
| 4 | 结构化膳食记录生成与领域适配 | [ch04_structured.tex](sections/ch04_structured.tex) |
| 5 | Prompt与LoRA实验研究 | [ch05_prompt.tex](sections/ch05_prompt.tex) |
| 6 | 阶段总结、研究限制与后续计划 | [ch06_summary.tex](sections/ch06_summary.tex) |

从项目根运行：

```powershell
& .\docs\report\midterm\build.ps1
```

依赖与开题工程一致：带中文支持的TeX Live、Windows中文字体、XeLaTeX与BibTeX。可设置 `TEX_BIN`，不依赖个人机器绝对路径。中间产物写入 `build/latex/`，成功后更新 `foodlens_midterm_v2.pdf`。中期工程自带模板、参考文献和必要案例资源，不需要编译开题工程；V1 仅保留本地；Git 交付 V2。

新增正式图表：[quantitative/](figures/quantitative/)，每图提供矢量PDF与350 dpi PNG。重绘命令（从项目根）：

```powershell
python -X utf8 docs/report/midterm/tools/plot_v2_results.py
```

脚本仅用Python标准库、TeX Live的PGFPlots/TikZ与Poppler，读取仓库内精简证据的冻结数据摘要、历史Test指标、六组CSV与已有Bootstrap区间。输入SHA-256记录在[source_manifest.json](figures/quantitative/source_manifest.json)，不重新训练、推理、评分或抽样。不同文本指标使用独立纵轴，名称识别为百分比，配对差为百分点。完整六组矩阵及配对统计保存在[中期实验依据](../../experiments/midterm-20261202/README.md)对应的CSV中。

如需重绘已提供的Caption Validation曲线，从项目根运行 `python docs/report/midterm/tools/plot_caption_curves.py`；需要仓库内精简实验依据、PGFPlots、XeLaTeX与Poppler。日常编译直接使用已提供图件，无需重新生成。该脚本只读取已有日志。

正式结果、开发Validation、目的抽样诊断及smoke分开呈现。教师最新日程以通知为准。完整权重及数据不在报告工程内，汇总证据、来源映射及完整归档的领取边界见[中期实验依据](../../experiments/midterm-20261202/README.md)。
