# CHB-MIT 四通道癫痫预测与时间顺序消融

[阶段总结](reports/chbmit/CHBMIT_STAGE_SUMMARY.md) · [九个主题的研究报告](reports/chbmit/README.md) · [源码导航](src/README.md) · [多分辨率对比图](reports/chbmit/09_resolution/comparison.png)

本分支基于 long-context-forecast，研究患者内跨发作预测。固定四导联、过去 5 分钟、未来 15 分钟、30 秒更新间隔，在 4 个开发病例的 7 次验证发作上比较 TCN、功率回归、记录背景与不同时间分辨率。5 秒功率输入的原序 AUC 为 0.6156，验证时重排后为 0.6151。当前结果未显示稳定的顺序优势，不能推断临床有效性。

## 新研究的安装与复核

~~~shell
python -m pip install -e ".[chbmit,dev]"
python -m pytest tests src/forecasting/tests src/preprocessing/tests
~~~

分支提供源码、测试、实验方案、报告和病例宏平均结果。原始 EEG、训练缓存、权重、逐端点预测和个体信号图留在本地。单元测试无需 EEG。复跑完整研究需准备 [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) 原始文件及本次开发集清单。第一阶段读取 data 下的 EDF 和 outputs/clean_forecast_20261106_v2 下的 records.json、events.json、policy.json。这些历史清单未发布，缺少它们时不能直接复现相同队列。详见[清洗规则](src/preprocessing/FORECAST_CLEAN.md)。

## 继承的通用预测与 HBSI 工具

下文为原有工具的目录和使用说明。四通道研究的命令和任务定义以各主题报告为准。

## 目录

```text
configs/                 可追踪的配置模板（本机路径覆盖用 *.local.yaml）
src/
  eeg_pipeline/          公共路径解析
  preprocessing/         旧版 Stage 1–3、数据加载与校验
  hbsm_loso/             HSMM / BOCPD / HBSI
  forecasting/           长历史形态/功率融合与未来事件预测
  Preprocessing.py       旧 notebook 大写导入兼容层
tests/                   单元测试与合成数据回归测试
notebooks/               探索性 notebook；不是生产入口
scripts/                 一次性维护与论文处理脚本
data/
  raw/                   不可覆盖的原始 EDF（也可配置仓库外路径）
  interim/               因果滤波信号与阶段性元数据
  processed/             按协议版本保存的最终索引、标签、划分
  external/              上游交付包
  subject_*/             已有数据的兼容位置，本次不搬动数组
outputs/                 运行结果、模型输出；不提交二进制
reports/                 图、指标、论文及渲染产物
docs/                    审查、交接、目录说明与历史文档
```

详细迁移映射见 [仓库布局说明](docs/REPOSITORY_LAYOUT.md)。GitHub 旧 README 保存在 `docs/archive/`，其中旧运行命令不再是当前入口。

## 安装

推荐新建虚拟环境，在仓库根目录执行：

```bash
python -m pip install -e ".[dev,preprocessing]"
# 需要数据加载器 / PyTorch 时另装 training extra；不会自动安装 GPU 专用版本。
python -m pip install -e ".[training]"
python -m pytest
```

只运行 HBSI 可使用 `python -m pip install -e .`，只依赖 NumPy。
运行长窗口实验使用 `python -m pip install -e ".[forecast,dev]"`。
当前提供依赖下限而非经全平台认证的锁文件；正式实验应另存环境版本。

## HBSI 与可视化

```bash
hbsi-run --data-dir data --output outputs/hbsi/run_001/results.pkl
hbsi-plot --input outputs/hbsi/run_001/results.pkl --data-dir data --output-dir reports/figures/run_001 --subjects subject_01
```

也可以使用 `python -m hbsm_loso.hbsi_main_loso` / `python -m hbsm_loso.hbsi_visualization`。
默认输出为 `outputs/hbsi/hbsi_loso_output_final.pkl`，已存在时需选择新路径或明确传入 `--overwrite`。
**pickle 只读取可信本地文件。** `--help` 不会加载数据或启动全量处理。

## 旧版预处理（复现实验，不是新预测协议）

先复制 `configs/preprocessing_legacy.yaml` 为 `configs/preprocessing.local.yaml`，设置真实 EDF 和信号目录。
配置中的相对数据路径相对于 YAML 文件；`CHBMIT_ROOT` / `EEG_SIGNAL_ROOT` 可覆盖路径，建议使用绝对路径。
运行前阅读审查报告中的时间轴、单位和缺失标注风险；不要把 Stage 1 输出指向已有冻结数据目录。

```bash
eeg-stage1 --config configs/preprocessing.local.yaml --output data/interim/stage1
eeg-stage2 --config configs/preprocessing.local.yaml --existing-metadata data/interim/stage1/metadata_all.parquet --output data/interim/stage2
eeg-stage3 --config configs/preprocessing.local.yaml --stage2-dir data/interim/stage2 --output data/processed/legacy_v2_2
eeg-validate --data-dir data/processed/legacy_v2_2 --baseline-dir data/interim/stage2
```

不安装命令行入口时，可用 `python -m preprocessing.stage1_edf_to_signals` 等模块形式。
包的默认目录不依赖启动位置；显式 CLI 相对路径仍按 shell 当前目录解释。
非 editable 安装时可用 `EEG_PROJECT_ROOT` 指定项目根目录。

## 实验边界

不随机拆分重叠窗口；LOSO 按实际患者分组；归一化只拟合训练折。
新预测任务通过 `forecast-prepare` 构建独立的未来事件标签和观察掩码，不能复用旧 `prediction_target`。它需要经核验的连续波形目录和真实发作事件表，不接受现有 TCN risk/embedding 代替 EEG。
既有结果仅移动保存，没有重新训练或宣称准确度提升。
