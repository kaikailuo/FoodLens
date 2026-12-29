# Food500 描述生成的十个节点

[十节点四项指标](FoodLens-10-nodes.csv) · [补测计划和输入指纹](plan.json) · [第 3 节点检查点](checkpoint-03.json) · [束搜索与三元组抑制](beam/README.md)

2026 年 12 月 28 日在 RTX 5090 上补齐历史测试集的比较，Python 3.12.3、Java 17，服务器 Git 基线 `aef6c1b`。10 个节点对应相同的 4,938 张测试图，保留截断。表格最后一列是另一批 1,993 张验证图。已有系统复用同一测试集，结果用于解释已选方案。

| 节点 | 来源 | 测试 CIDEr-D |
| --- | --- | --- |
| 1–2 整图 GRU、网格基线 | 归档测试 | 0.24474、0.32330 |
| 3–6 解冻与分类、双编码器、菜名提示、SCST | 从检查点补推后计分 | 0.36909、0.83535、0.93425、0.99942 |
| 7–8 三模型首选、图文重排 | 归档预测补评分 | 1.01200、1.02710 |
| 9–10 原重排、新重排 | 归档测试 | 1.03945、1.05454 |

第 3 到第 4 节点同时改变了多项设置。单独固定第 4 节点的双编码器 CE 权重后，从贪心且关闭抑制改为束宽 5 且开启抑制，CIDEr-D 提高 0.04200。最终配置与第 4 节点逐字节一致。其余差值不能直接归因于第二个编码器。

## 复核与复跑

向实验负责人领取以下两份完整归档，各自解压到对应目录，确保 SHA256SUMS 直接位于目录下。仓库只收录汇总、方案、脚本和必要封存指纹。

| 仓库根目录下的位置 | 原包与 SHA256 |
| --- | --- |
| `outputs/caption-test-p14-20261228-2212/` | result.tar.gz `1d331a3aaf16b33792139c23feb5f5b320f59f98410c344d68a1bc572213dda9` |
| `outputs/caption-beam-ablation-20261228-2236/` | results.tar.gz `61bc248c5071a4523ec2c768bd0215842060f55aa0cecbef0ec308e4cff692f5` |

在仓库根目录运行。第一条仅需 Python 3.12，第二条使用工程 CPU 环境和 NumPy。两条都读原始归档并比对仓库表格，不执行推理。验证列只对第 3–8 节点检查计划中的分数。

```bash
python -B -X utf8 docs/experiments/20261228/caption/verify_local.py
python -B -X utf8 docs/experiments/20261228/caption/beam/verify.py
```

[服务端入口](run.sh)和[补测程序](retest.py)只处理第 3–8 节点。在原 Linux 工程 `foodlens_engineering/artifacts/` 下新建空目录，复制两个文件再从新目录执行 `bash run.sh >run.log 2>&1`。需还原计划中的历史测试清单、Food500 数据、特征、模型、归档预测和评分环境。四组消融另依赖 `artifacts/caption-test-p14-20261228-2212/node-04/` 及其上级计划，按[消融说明](beam/README.md)在另一个空目录执行。只读核验无需准备服务器环境。
