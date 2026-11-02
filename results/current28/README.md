# 当前28数据集实验结果

## 文件对应

- `comparison/auc_mean.csv`、`auc_std.csv`、`auc_mean_sd.csv`：28×11比较表，AUC为0至1。
- `comparison/run_details.csv`：924项逐次结果（28×11×3）。
- `comparison/selected_parameters.json`：各次实际参数，保留原字段。
- `datasets.csv`：28个数据集信息。
- `ablation/fusion_components.csv`、`core_components.csv`：两组消融及逐种子参数。
- `runtime/`：固定参数评分的168次计时、汇总及环境记录。
- `sensitivity/`：β、α、L固定参数曲线及宏平均。
- `provenance/`：原始归档协议、版本和范围记录；其中主协议描述更大的原始实验范围，当前汇总仅采用本目录28个数据集、11种方法。

## 汇总

GBFES平均AUC为86.79%，GBMOD为84.24%。本目录不包含全部原始分数和模型权重，未在本地重新运行正式实验。
