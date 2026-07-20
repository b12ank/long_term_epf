# Long-term Electricity Price Forecasting (long_term_epf)

基于 DLinear 模型的山东省电力市场价格中长期预测系统（主要用于输出D+2~D+7电价预测结果），支持日前电价和实时电价两种预测任务。

## 特点

- **双任务支持**：日前电价预测（168 步，7 天D+1 - D+7）和实时电价预测（192 步，8 天D+0 - D+7）
- **生产模式**：训练全部数据并自动生成未来时间戳的预测结果
- **模型扩展**：在 `models/` 目录下添加 `.py` 文件即可注册新模型

## 项目结构

```
├── main.py                  # 顶层入口：解析 CLI → 加载 YAML → 路由到 pipeline
├── run.py                   # 底层实验引擎（训练/评估/预测单次实验）
├── cli/
│   └── parser.py            # 集中式 CLI 参数解析
├── runners/
│   └── pipeline_router.py   # 按 --pipeline 名称分发到各管道
├── pipelines/               # Pipeline 管道（EPF 风格）
│   ├── _shared.py           # 共享常量、解析器、build_runpy_cmd()
│   ├── _experiment.py       # 进程内实验运行器（publish 用）
│   ├── sync_dataset_pipeline.py  # 从 MySQL 同步原始数据
│   ├── train_pipeline.py    # 训练管道（model×dataset 循环 → 子进程 run.py）
│   ├── production_pipeline.py    # 生产预测管道
│   └── publish_pipeline.py       # 预测 + 结果入库（不落盘）
├── configs/                 # Pipeline 默认配置（YAML）
│   ├── train.yaml
│   ├── production.yaml
│   ├── sync_dataset.yaml
│   └── publish.yaml
├── data_provider/           # 数据加载与预处理
│   ├── data_loader.py       # 数据集类（Dataset_Custom）
│   └── data_factory.py      # 数据工厂，按名称路由到对应数据集
├── models/
│   └── DLinear.py           # DLinear 模型实现
├── exp/
│   ├── exp_basic.py         # 基础实验类（自动发现模型）
│   └── exp_long_term_forecasting.py  # 训练/验证/测试/生产预测
├── layers/                  # 网络层（序列分解等）
├── utils/
│   ├── logging_config.py    # 结构化日志（文件 + 控制台）
│   └── database_operate.py  # 数据库操作（入库/查询）
├── checkpoints/             # 训练好的模型权重（gitignore）
├── dataset/                 # 原始数据（gitignore）
│   └── shandong_pmos_hourly.csv
├── production_results/      # 生产预测输出（gitignore，train/production 管道生成）
├── logs/                    # 运行日志（gitignore）
├── .gitignore
├── .env                     # 数据库连接等敏感配置（gitignore）
└── requirements.txt         # Python 依赖
```

## 复现步骤

### 1. 环境要求

- Python 3.10+（本地使用python3.11）
- CUDA 可用 GPU（推荐，CPU 模式也可用 `--cpu` 参数）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 准备数据
同步数据集
根目录下执行：
```shell
python main.py --pipeline sync_dataset
```

```
dataset/
├── shandong_pmos_hourly.csv
└── shandong_pmos_hourly.xlsx
```

### 4. 运行生产预测（本地保存预测结果）

在项目根目录下执行：

```bash
python main.py --pipeline production --predict_date 2026-06-30
```

该命令会：
1. 分别训练 DLinear 日前电价和实时电价预测模型
2. 自动预测日前电价（168 小时/7 天）和实时电价（192 小时/8 天）
3. **注意：** --predict_date为2026-06-30时，意味着日前电价输出2026-07-01 01:00:00 ~ 2026-07-08 00:00:00共168个时刻，实时电价输出2026-06-30 01:00:00 ~ 2026-07-08 00:00:00共192个时刻
4. 预测结果保存到 `production_results/` 目录
5. 预测结果以 CSV 格式输出到 `production_results/`，包含 `timestamp`、`predicted_price` 列，若预测区间存在历史实际值则额外包含 `actual_price` 列。


### 5. publish pipeline（预测 + 入库）

同步好数据集后执行，自动根据今天日期同时预测日前电价和实时电价，并将结果写入 `epf_mlt_forecast_result` 表（不落盘 CSV）。

```bash
python main.py --pipeline publish
```

也可指定日期：
```bash
python main.py --pipeline publish --predict_date 2026-07-20
```

## production和publish可选参数

| 参数                          | 说明                                     |
|-----------------------------|----------------------------------------|
| `--model DLinear`           | 指定模型（默认 DLinear）                       |
| `--dataset all`             | 指定数据集（dayahead / realtime / all，默认all） |
| `--predict_date 2026-06-30` | 预测基准日期（默认当天；日前输出 D+1~D+7，实时输出 D+0~D+7） |
| `--cpu`                     | 强制使用 CPU                               |
| `--seq_len 336`             | 输入序列长度（默认 336，即 14 天）                  |
| `--learning_rate 0.001`     | 学习率                                    |
| `--train_epochs 10`         | 训练轮数                                   |

示例：

```bash
# 仅预测日前电价
python main.py --pipeline production --predict_date 2026-06-30 --dataset dayahead

# 仅预测实时电价
python main.py --pipeline production --predict_date 2026-06-30 --dataset realtime

# 使用 CPU 训练
python main.py --pipeline production --predict_date 2026-06-30 --cpu

# 预测并入库（默认当天）
python main.py --pipeline publish
```
