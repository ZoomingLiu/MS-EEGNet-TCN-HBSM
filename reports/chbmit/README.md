# CHB-MIT 四通道研究导航

建议从[阶段总结](CHBMIT_STAGE_SUMMARY.md)开始。需要核对初始假设时，参阅[最初的研究评审](CHBMIT_research_review_20261217.md)。下表按研究问题分组，编号便于按依赖顺序复现。

| 方向 | 研究问题 | 报告 |
|---|---|---|
| 数据与队列 | 通道和掩码如何影响可用发作数量？ | [01 通道覆盖](01_coverage/REPORT.md) |
| 数据与队列 | 独立 EDF 和同病例跨文件补历史的差异有多大？ | [02 单文件基线](02_four_channel/REPORT.md) · [03 跨文件历史](03_edf_history/REPORT.md) |
| 训练与误差 | 类别比例和损失函数如何影响预测？ | [04 类别不平衡](04_class_balance/REPORT.md) · [05 误差分解](05_error_analysis/REPORT.md) |
| 背景与信号 | 模型是否受文件背景影响？高分对应哪些信号？ | [06 匹配对照](06_record_controls/REPORT.md) · [07 原始信号和频谱](07_eeg_signals/REPORT.md) |
| 时间动态 | 改变顺序和分辨率是否影响预测？ | [08 分钟顺序](08_temporal_order/REPORT.md) · [09 多分辨率](09_resolution/REPORT.md) |

[源码与命令](../../src/README.md) · [路径定义](../../src/eeg_pipeline/chbmit_paths.py) · [仓库首页](../../README.md)

本批开发实验始于 2026-12-17。每个主题的 REPORT.md 为阅读入口，已有的 PROTOCOL.md 保留评分前方案。本地目录还包含图、预测、缓存、模型权重与复现所需的中间文件。此分支保留 Markdown、汇总表和分辨率对比图，克隆后需自行生成本地结果。archive 保存 2026-11-16 的历史审计脚本快照，不作为当前运行入口。
