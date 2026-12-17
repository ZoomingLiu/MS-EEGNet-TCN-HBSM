# CHB-MIT 研究源码

[报告导航](../reports/chbmit/README.md) · [阶段总结](../reports/chbmit/CHBMIT_STAGE_SUMMARY.md)

| 实验 | 代码 |
|---|---|
| 通道覆盖 | [channel_audit](preprocessing/channel_audit.py) · [channel_coverage](preprocessing/channel_coverage.py) |
| 四导联、跨文件补历史、类别不平衡 | [four_channel](forecasting/four_channel/) |
| 误差分解、记录混杂、信号分析 | [diagnostics](forecasting/diagnostics/) |
| 时间顺序与多分辨率消融 | [temporal](forecasting/temporal/) |
| 输入与结果路径 | [chbmit_paths](eeg_pipeline/chbmit_paths.py) |

安装见[仓库首页](../README.md)。各实验命令见编号报告，按 01–09 顺序运行。05 只分析已有预测。重建实验需自行准备原始数据和开发集划分。报告中的本地生成文件未随代码发布。
