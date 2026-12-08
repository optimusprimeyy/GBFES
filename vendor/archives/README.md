# 代码目录

## 当前版本

`current28/main_snapshot/code/` 包含批量评分、预处理及实验工具；配套 `runtime/` 保留归档中提供的GBFES和基线源码。

`current28/runtime_snapshot/frozen/gbfes/` 为运行时间实验使用的冻结GBFES实现；`frozen/batch/` 为批次评分与预处理。`code/measure.py`、`code/run_serial.py` 等为服务器计时入口。

`current28/plotting/` 为最终28数据集的敏感性绘图脚本。

以上文件按原始字节复制，保留其服务器路径和依赖，不能直接保证在任意电脑运行。DIF依赖PyOD实现；当前归档未包含完整的DIF扩展训练入口，不能声称本仓库足以从头复现所有11种方法。各次配置保存在 `results/current28/comparison/selected_parameters.json`，环境和协议在结果目录中。

## 历史代码

`r3_snapshot/`、`baseline_snapshot/`、`legacy/`、`analysis/` 保留此前版本，不作为当前28数据集实验的统一运行入口。旧版24数据集统计不适用于当前比较。

整理仅更新文件组织和说明，没有修改算法公式或重新执行训练。
