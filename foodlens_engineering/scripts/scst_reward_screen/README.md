# Caption B 四种 SCST 奖励的配对筛选

2026-12-21 在 RTX 4090 D 上以种子 42 完成四组各 300 步，每 100 步在相同的 512 条开发样本上评估。完整验证集有 1993 条，尚未进行全量验证或测试。各组批次顺序和抽查的增强一致，12 次评估均无缺失或失败。训练集用于校准奖励，实体指标来自规则提取，CLIP 同时用于训练和评价。

[原始方案](plan.json) 保存了当时的环境、输入及原脚本哈希。提交版将机器路径改为环境变量，裁掉了无关的历史训练入口。准备脚本只在新目录中应用 Caption B 补丁，并核对所有实验模型源码哈希。原始运行目录为服务器上的 `artifacts/scst-reward-screen-v1/`，其中保留完整预测、模型和脚本。

## 复现实验

在本次提交的 `foodlens_engineering/` 下运行。需要 Git 历史中可访问的归档提交 `683351e99d8c310a223acc40565e5ed694f38183`。使用 Linux、GNU patch、Java、CUDA、工程训练环境和 nltk 3.9.2。安装 WordNet 和 averaged_perceptron_tagger_eng，将 NLTK_DATA 指向资源目录。按 clip-revision.json 的 revision 下载 openai/clip-vit-base-patch32（含 pytorch_model.bin），将 FOODLENS_CLIP 指向该目录。

按 data/README.md 准备图片。请从项目组 AutoDL 原实验归档按原目录复制以下输入到本地 artifacts/，数据、预测和权重不随 Git 分发。新检出仅运行 prepare.py 就能验证源码。

- required-20261125-accelerated/caption-b/best.pt
- scst-formal-20261203T001457/ 下的 caption_manifest.jsonl、train_df.json
- b-scst-screen-v1/ 下的 source-hashes.json、validation_subset.jsonl、baseline_predictions.jsonl、baseline.json、comparison-300.json
- 如需重算已有 A/B 结果的补充指标，另取 scst-eta-screen-v2/ 和 b-scst-screen-v1/ 的 baseline_predictions.jsonl 与 eta-*/predictions-*.jsonl。

```bash
python scripts/scst_reward_screen/prepare.py reward-rerun-01
python artifacts/reward-rerun-01/preflight.py
python artifacts/reward-rerun-01/run_experiment.py
```

每次换用新目录名。预检会生成实体规则并验证图文匹配。成功后 status.json 应为 completed，comparison.json 应含四组结果。保留基线，按实体宏 F1 和 CLIPScore 比较候选，CIDEr-D 相对下降上限为 2%。最终选择仍需全量验证和盲评。

## 原始开发集结果

| 奖励 | 步数 | CIDEr-D | 实体宏 F1 | CLIPScore | 截断数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基线 | 0 | 0.36215 | 0.21183 | 0.68669 | 13 |
| cider | 100 | 0.36409 | 0.21143 | 0.68562 | 18 |
| cider | 200 | 0.32638 | 0.20349 | 0.68381 | 12 |
| cider | 300 | 0.34925 | 0.21197 | 0.68741 | 10 |
| entity | 100 | 0.35716 | 0.21406 | 0.68760 | 17 |
| entity | 200 | 0.33106 | 0.21173 | 0.68572 | 14 |
| entity | 300 | 0.32045 | 0.21186 | 0.68471 | 12 |
| cider-entity | 100 | 0.37510 | 0.21373 | 0.68601 | 20 |
| cider-entity | 200 | 0.33398 | 0.20788 | 0.68506 | 19 |
| cider-entity | 300 | 0.34313 | 0.21109 | 0.68484 | 12 |
| cider-clip | 100 | 0.36097 | 0.21026 | 0.68838 | 15 |
| cider-clip | 200 | 0.33029 | 0.20646 | 0.68604 | 12 |
| cider-clip | 300 | 0.34498 | 0.21579 | 0.68841 | 10 |
