# FoodLens 书面中期报告

阅读：[V2 完善稿 PDF](foodlens_midterm_v2.pdf)。主文件：[foodlens_midterm.tex](foodlens_midterm.tex)；正文：[sections/](sections/)；绘图交接：[FIGURE_HANDOFF.md](FIGURE_HANDOFF.md)。V2保留八章主线，集中讨论研究限制，将原始证据合并为附录索引，修正Hybrid矩阵维度和比较条件，补入基础文献与六类定量图。5张手绘复杂图（含新增Qwen+LoRA）保持占位，成员贡献仍待实际记录确认。

从项目根运行：

```powershell
& .\docs\report\midterm\build.ps1
```

依赖与开题工程一致：带中文支持的TeX Live、Windows中文字体、XeLaTeX与BibTeX。可设置 `TEX_BIN`，不依赖个人机器绝对路径。中间产物写入 `build/latex/`，成功后更新 `foodlens_midterm_v2.pdf`。中期工程自带模板、参考文献和必要案例资源，不需要编译开题工程；V1 仅保留本地；Git 交付 V2。

新增正式图表：[quantitative/](figures/quantitative/)，每图提供矢量PDF与350 dpi PNG。重绘命令（从项目根）：

```powershell
python -X utf8 docs/report/midterm/tools/plot_v2_results.py
```

脚本仅用Python标准库、TeX Live的PGFPlots/TikZ与Poppler，读取仓库内精简证据的冻结数据摘要、历史Test指标、六组CSV与已有Bootstrap区间。输入SHA-256记录在[source_manifest.json](figures/quantitative/source_manifest.json)，不重新训练、推理、评分或抽样。不同文本指标使用独立纵轴，名称识别为百分比，配对差为百分点。正文完整矩阵和配对数表保留于附录。

如需重绘已提供的Caption Validation曲线，从项目根运行 `python docs/report/midterm/tools/plot_caption_curves.py`；需要仓库内精简实验依据、PGFPlots、XeLaTeX与Poppler。日常编译直接使用已提供图件，无需重新生成。该脚本只读取已有日志。

正式结果、开发Validation、目的抽样诊断及smoke分开呈现。成员实际贡献占位待成员填写；教师最新日程以通知为准。完整权重及数据不在报告工程内，原始证据目录由附录展开。
