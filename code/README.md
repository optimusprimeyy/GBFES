# 代码版本说明

r3_snapshot：最终D版GBFES代码与协议，保留服务器依赖，尚未迁移为本地一键运行。
baseline_snapshot：全量实验归档的统一基线代码，包含run_benchmark.py、benchmark_deep.py等。原始训练配置优先参照results/deep_configurations。
legacy：原GitHub仓库Code、Datasets原样保留，旧版演示不代表R3协议。
analysis：来自R3_reproducibility的统计/筛选脚本，路径仍需按原上下文配置。历史统计文件可能采用不同tie处理；论文当前数值3.6056 / 1.8266 / CD 3.4014，详见检查报告。

本次仅归档和组织代码，没有改算法、重跑或覆盖历史实验。
