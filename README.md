# GBFES：论文与实验协作仓库

本仓库按论文、代码、结果、修改记录组织，方便共同审阅和修改。

## 目录

- `paper/main.tex`：当前标记版正文，来自本次上传的 `GBFES_INFFUS (1).zip` 中的 `GBFES_R3.tex`。
- `paper/references.bib`：正文文献；`paper/figures/`：正文实际引用的图片。
- `paper/response/name.tex`：当前回复信，配套类文件和图片在同目录。
- `code/r3_snapshot/`：R3最终GBFES评分实现、协议和版本记录的服务器快照。
- `code/baseline_snapshot/`：全量实验归档中的比较算法及统一实验入口快照。
- `code/legacy/`：此次整理前仓库中的原代码与原数据，保留供追溯；不代表R3的全部数据或最终实现。
- `code/analysis/`：统计复算等归档脚本。
- `results/r3/`：完整82个范围、论文展示24个子集的结果、参数与来源信息。
- `results/supplement_20261029/`：带宽消融、敏感性和统一计时材料。
- `results/sensitivity_L_20261030/`：扩展L取值实验的汇总及明细。
- `results/matlab_user_materials/`：用户提供的MATLAB矩阵与输出，保留原名；论文实际引用图在paper/figures中。
- `results/deep_configurations/`：四种深度方法的984份正式配置及审计代码。
- `notes/`：检查报告、历史版本和整理说明。

## 查看与编译论文

正文以 `paper/` 为编译工作目录，主文件为 `main.tex`；需elsarticle及正文列出的LaTeX依赖。
回复信以 `paper/response/` 为工作目录，主文件为 `name.tex`，使用随附的 `ar2rc.cls`。
可分别上传这两个目录到Overleaf，设置各自主文件。不要把notes中的旧稿设为编译入口。
本次整理仅重命名正文入口/文献并更新图片路径，没有改写论文论证或实验结果；尚未进行LaTeX编译验收。

## 实验范围和参数

完整评估包含82个数据集、12种方法、三次划分。论文展示的24个数据集是查看测试结果后选取的探索性子集，不是独立确认集；完整结果与筛选记录保留在results/r3中。
划分种子为42/43/44，深度训练种子为10042/10043/10044。四种深度方法采用固定配置训练200轮。
最终GBFES包含带宽尺度适配、局部方案A、最近1个MGB扩展、L=8及稳定数值排序。详细设置见code/r3_snapshot中的协议和实现。

## 代码运行状态

这里保留的是实际实验源代码快照，不是已经完成跨平台迁移的一键复现包。
R3快照仍依赖服务器的 `/GBFES/Comparison_Methods/` 路径、历史缓存、冻结索引和依赖环境；不能直接把旧版演示脚本当成R3运行入口。
本地尚未重新执行这些实验。运行前请核对快照的common.py、protocol.json、environment.json及对应输入位置。
现有legacy数据是原仓库数据，不包含全部82个数据集；大体积分数、模型权重和完整服务器缓存未复制入本仓库。

## 协作约定

正文修改paper/main.tex，回复修改paper/response/name.tex；更新表格时注明results中的数据来源。
原始结果保留不覆盖，新实验放独立目录。提交前检查正文/回复一致性，再由最新标记稿生成清洁版。
最新上传包里的unmarked文件仍作为历史材料保留，不能未经检查直接作为最终清洁版。
本次仅整理本地文件；没有提交、推送、更改远端可见性或邀请协作者。
