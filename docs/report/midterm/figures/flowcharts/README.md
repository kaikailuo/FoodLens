# 中期报告原生流程图

图1与图13由LaTeX/TikZ直接绘制，2026-12-06替换原占位；无需生图模型、外部图片或额外导出步骤。

| 图 | TikZ源码 | 正文引用位置 | 稳定label |
| --- | --- | --- | --- |
| 1：两任务总体框架 | [system_overview.tex](system_overview.tex) | [ch02_system_experiments.tex](../../sections/ch02_system_experiments.tex) | `fig:system-overview` |
| 13：Prompt与LoRA研究流程 | [prompt_study.tex](prompt_study.tex) | [ch05_prompt.tex](../../sections/ch05_prompt.tex) | `fig:prompt-study` |

正文以`\input`接入包含figure环境的源码；字体、颜色和箭头依赖[共享样式](../../styles/figure_style.tex)。标签仅定义一次，保留原图序与后续交叉引用。图内采用原生文字与矢量线条，修改后从项目根执行：

```powershell
& .\docs\report\midterm\build.ps1
```

构建输出[中期报告PDF](../../foodlens_midterm_v2.pdf)，中间文件在`build/latex/`。此操作不训练模型、不生成预测、不重算实验指标。

事实边界：

- 图1区分RGB并行推理、固定任务指令、Train监督、离线真值及初始化复制；没有Caption文本到Hybrid的级联。SCST状态已按12月3日完成、12月5日核验的首轮对照更新；Judge与人评仍待正式评价，不能按绘图日期推断新的实验进度。
- 图13的12张来自历史Test目的选样；48张指令筛选样本包含在414张开发Validation中，剩余366张不作为独立Test。48+366的输出扩展对应原模型/P2条件。
- 六组矩阵是3个模型与2个推理指令的组合，不是6次独立训练；L1从同一基座重新初始化，两个LoRA训练均用P0生成Validation输出选模。新六组Test按正文标为尚未完成，并保留历史Test接触限制。
- 箭头与注释的语义以图内图例和caption为准，样本数、数据划分与阶段状态依据第2章、第5章及第6章论述。
