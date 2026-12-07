# 中期报告架构图

2026-12-06接入用户提供的三个单页PDF，使用相对路径嵌入，不依赖仓库外的原始目录。A/B和Hybrid按原始文件逐字节复制；LoRA原件保存为[qwen_lora_source.pdf](qwen_lora_source.pdf)，正文使用Ghostscript规范化后的[qwen_lora.pdf](qwen_lora.pdf)。保留正文原有图题和label，由LaTeX自动编号。

| 仓库图件 | 提供的原文件名 | 正文label | 报告图号 |
| --- | --- | --- | --- |
| [caption_ab.pdf](caption_ab.pdf) | 图3模型AB.pdf | `fig:caption-architectures` | 3 |
| [hybrid_v2.pdf](hybrid_v2.pdf) | 图4 Hybrid.pdf | `fig:hybrid-v2` | 8 |
| [qwen_lora.pdf](qwen_lora.pdf) | 图9 Lora.pdf | `fig:qwen-lora` | 9 |

Hybrid原文件名中的“图4”不作为正文编号，当前报告按原有顺序编号为图8。接入仅替换对应占位，不重新绘制图件；LaTeX使用`clip`限制PDF绘制边界。LoRA另使用Ghostscript的pdfwrite设备重写PDF，以处理WPS导出图件嵌入后背景越界遮住页眉的问题；保持矢量内容，并已渲染核对。后续内容修订仍参照[绘图交接要求](../../FIGURE_HANDOFF.md)。

同日，图1总体框架与图13研究设计的占位已改为原生TikZ流程图，由正文直接`\input`编译；源码与事实边界见[流程图说明](../flowcharts/README.md)，不依赖本目录的PDF图件。

LoRA规范化命令（从项目根执行，TeX Live的`rungs`封装Ghostscript；日常构建直接使用已提供图件）：

```powershell
rungs '-dSAFER' '-dBATCH' '-dNOPAUSE' '-sDEVICE=pdfwrite' '-dCompatibilityLevel=1.7' '-sOutputFile=docs/report/midterm/figures/architecture/qwen_lora.pdf' 'docs/report/midterm/figures/architecture/qwen_lora_source.pdf'
```

SHA-256：

```text
caption_ab.pdf  9b064f2c2c7e778b1671e14a7bbebaa4dc8e88f8f65a9e6e7a09cc66ace42053
hybrid_v2.pdf   0f391401b1ebfd0fea0ec9c7da2e4c23bb84cc1681f962f3b6523125348be576
qwen_lora_source.pdf  dca9b7cbaf81ea21e3a2eb80900dbfa3e95d0f0571dce7c49e6c2613e53f6a38
qwen_lora.pdf   0add051a937611a3f1f3e48e5c8bb4df17290284b56bff875974c7d79c704ce9
```
