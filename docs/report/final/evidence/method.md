# 差值监督的实现与复算

## 版本依据

正式测试的 [provenance.json](provenance.json) 记录验证版本 `0b9cbd933395fcad1d2add5a32bbcc5f0d85124a` 和推理版本 `08e5a681a2de306d062fd7713af1f144d8927b0d`。选型清单 [selection.json](selection.json) 的 `base_code` 字段另记为 `5bde27d`。以清单中的哈希核对数据、权重及训练配置，以正式测试记录中的两个版本查实现。

可在 [FoodLens 实验归档版本](https://github.com/kaikailuo/FoodLens/tree/3c4ffd5d43614838b739faeb0e471a2e2b9614c7)查看源码与结果。下列文件名均相对 `foodlens_engineering/`。两版的 `scripts/loop_quantity.py` 哈希相同。下表同时列出验证版本的两份配置哈希，其值与选型清单相符。

| 文件 | SHA-256 |
|:---|:---|
| `scripts/loop_quantity.py` | `3d8a4536ed5de930cde6c32a2273b1fb6c5f2fa009853b216f5ff8deebd941e3` |
| `configs/loop/quantity-control.json` | `69ae3abff365fc34e2f56755a371e3c2d3134b4cee2eb60e2e2b3b2c047201a4` |
| `configs/loop/quantity.json` | `236f02b06a337358a8b40f043e217537203eb91fc727b8b1a0e7c5ac0688d768` |

在含上述提交的完整仓库中，以下只读命令可以定位方法。哈希命令使用 Linux 的 sha256sum。

~~~bash
git show 0b9cbd9:foodlens_engineering/scripts/loop_quantity.py
git show 0b9cbd9:foodlens_engineering/scripts/loop_quantity.py | sha256sum
git show 08e5a68:foodlens_engineering/scripts/loop_quantity.py | sha256sum
git show 0b9cbd9:foodlens_engineering/configs/loop/quantity-control.json
git show 0b9cbd9:foodlens_engineering/configs/loop/quantity.json
git show 08e5a68:foodlens_engineering/scripts/loop_integrate.py
~~~

## 从训练标注到正式推理

| 报告位置 | 源码位置 | 可复核内容 |
|:---|:---|:---|
| 6.1，图 11 | `scripts/loop_quantity.py` 中的 `training_pairs` | 保持训练集顺序。前一条的食材名与克重集合非空，严格包含于后一条，整餐重量递增。 |
| 6.2，图 12 | [复算脚本](check_pairs.py) 与 [30 对明细](carrot.csv) | 仅多一个二元组且食材名为 carrot 的描述性统计。行号从 1 开始，照片取图对中的后一张。 |
| 6.3，图 13c | `scripts/loop_meal.py` 与 `scripts/loop_quantity.py` 中的 `QuantityNet`、`estimate` | 全局和 8×8 局部特征。总量顺序为总重量、热量、蛋白质、脂肪、碳水化合物，另有由食材存在标签求和得到的类别数。标准化参数只用训练集拟合。 |
| 6.4 至 6.5，图 13a | `scripts/loop_quantity.py` 中的 `fit` | 追加 16 对训练样本，两端视角索引一致。单图损失覆盖整批。预测差与目标差在六个维度计算 Smooth L1，参数 β 为 0.25。 |
| 7.1，表 12 | [验证诊断](validation-diagnostics.json) 的 `quantity`、`replication` | 无图对为 direct，同图权重 0 为 control，权重 0.6 为 difference。第一组含三种条件，第二组只有后两种。区间按验证集顺序用长度 10 的连续块配对抽样，种子 42，重复 5,000 次。 |
| 7.4 至 7.5，图 16 | `scripts/loop_integrate.py`、`configs/loop/integration.json` 与正式记录的 `configuration.meal` | base_recall 方案使用原总量分支 0.35、第一组差值分支 0.65。单网内部的区域汇聚与整图回归权重另为 0.55 与 0.45。 |
| 7.5 至 7.8 | [正式结果](results.csv)、[测试诊断](diagnostics.json) | 测试集按同一张图对齐两版系统。组间频次替换只调整汇总时的权重。 |

两组种子依次为 2026、123、777 和 19、2027、87。每组三个模型中，第一、第三个使用 DINOv2 与 SigLIP2，第二个只用 SigLIP2。网络对单图不同视角独立预测，各视角输出还原为原单位、截断至非负，随后对视角和组内模型求平均。部署时不使用相邻图片或真实食材标签。

## 本地复算

以下命令从报告文件夹运行。第一个命令仅用本包内的汇总表和明细。第二个命令另需课程原始训练标注，其 SHA-256 应为 `29a3742405361c00f8f8908bec7c5944a762b3e5529e5fd9e84d6bc95265c856`。

~~~text
python -X utf8 evidence/verify.py
python -X utf8 evidence/check_pairs.py /path/to/data/annotations/train.jsonl
~~~

[复算输出](pairs.txt) 保留 1,159 对、597 条链、30 对胡萝卜及表 12 差值的检查结果。第 46、47 条的 59.0 kcal 是训练标注的差。图 14 为解释目标函数而构造。表 12 衡量 414 张验证图的单图回归误差，表 14 衡量 506 张测试图上的完整系统。表 12 和表 14 的区间取自归档诊断，表 13 另按连续链从逐图残差复算。


[增量复算](increments/README.md) 对应 7.2、7.3、表 13 和图 15。
