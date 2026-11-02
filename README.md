# GBFES

Granular-Ball Fuzzy Entropy Based Multi-Granularity Fusion Model for Anomaly Detection.

## 目录

- `paper/main.tex`：论文正文；`paper/figures/`：配套图片。
- `response/name.tex`：回复信，类文件、文献、图片和PDF保留在同目录。
- `code/current28/`：当前实验的服务器代码快照和敏感性绘图脚本。
- `results/current28/`：28个数据集、11种方法的比较结果，以及消融、计时和敏感性数据。
- `notes/`：既有修改记录与检查材料。

## 当前实现

GBFES融合粒球层面的GRFE与样本层面的GBLOF，包含带宽尺度适配、MGB合并、最近一个MGB的局部邻域扩展，以及稳定数值计算和排序。正式设置为L=8、邻居数上限8；α范围0.1至0.9，步长0.1；β范围0.05至1.00，步长0.05。

比较包含GBFES及HBOS、COPOD、ECOD、DIF、FGAS、MFGAD、WFRDA、DRL、GBMOD、MGBOD。划分种子42、43、44；DRL和DIF训练种子10042、10043、10044。结果报告三次均值及样本标准差。

## 使用结果

表3对应 `results/current28/comparison/`；表4、表5对应 `ablation/`；运行时间对应 `runtime/`；参数敏感性对应 `sensitivity/`。比较AUC及标准差CSV使用0至1单位，消融表的单位见列名和源文件。实验口径与文件来源见 `results/current28/README.md`。

## 使用代码

当前代码入口与依赖说明见 `code/README.md`。这些是原样保留的服务器快照，包含服务器路径和外部依赖，并非一键复现包。未在本地重新运行正式实验。数据集、模型权重及大体积分数文件未完整打包。

正文以 `paper/` 为工作目录编译 `main.tex`。历史代码不作为当前实验入口。本次整理未修改算法、未重跑实验、未提交或推送远端。

回复信以 `response/` 为工作目录编译 `name.tex`，使用同目录的 `ar2rc.cls`。
