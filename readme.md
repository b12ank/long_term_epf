# Long-term Electricity Price Forecasting (long_term_epf)

基于 DLinear 模型的山东省电力市场价格中长期预测系统（主要用于输出D+2~D+7电价预测结果），支持日前电价（日前电价）和实时电价（实时电价）两种预测任务。

## 特点

- **双任务支持**：日前电价预测（168 步，7 天D+1 - D+7）和实时电价预测（192 步，8 天D+0 - D+7）
- **生产模式**：训练全部数据并自动生成未来时间戳的预测结果
- **模型扩展**：在 `models/` 目录下添加 `.py` 文件即可注册新模型

## 项目结构

```
├── main.py                  # 顶层启动入口
├── run.py                   # 命令行参数解析与实验循环
├── data_provider/           # 数据加载与预处理
│   ├── data_loader.py       # 数据集类（Dataset_Custom）
│   └── data_factory.py      # 数据工厂，按名称路由到对应数据集
├── models/
│   └── DLinear.py           # DLinear 模型实现
├── exp/
│   ├── exp_basic.py         # 基础实验类（自动发现模型）
│   └── exp_long_term_forecasting.py  # 训练/验证/测试/生产预测
├── layers/                  # 网络层（序列分解等）
├── utils/                   # 工具函数（指标、特征工程、早停等）
├── checkpoints/             # 训练好的模型权重（gitignore）
├── dataset/                 # 原始数据（gitignore）
│   └── shandong_pmos_hourly.csv
├── production_results/      # 生产预测输出（gitignore）
│   ├── dayahead_*_prediction.csv
│   └── realtime_*_prediction.csv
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

将数据文件 `shandong_pmos_hourly.csv` 放入 `dataset/` 目录：

```
dataset/
└── shandong_pmos_hourly.csv
```

### 4. 运行生产预测

在项目根目录下执行：

```bash
python main.py --production --predict_date 2026-06-30
```

该命令会：
1. 分别训练训练 DLinear 日前电价和实时电价预测模型
2. 自动预测日前电价（168 小时/7 天）和实时电价（192 小时/8 天）
3. **注意：** --predict_date为2026-06-30时，意味着日前电价输出2026-07-01 01:00:00 ~ 2026-07-08 00:00:00共168个时刻，实时电价输出2026-06-30 01:00:00 ~ 2026-07-08 00:00:00共192个时刻
4. 预测结果保存到 `production_results/` 目录


### 5. 查看结果

预测结果以 CSV 格式输出到 `production_results/`，包含 `timestamp`、`predicted_price` 列，若预测区间存在历史实际值则额外包含 `actual_price` 列。

## 可选参数

| 参数 | 说明 |
|---|---|
| `--model DLinear` | 指定模型（默认 DLinear） |
| `--dataset all` | 指定数据集（all / dayahead / realtime） |
| `--cpu` | 强制使用 CPU |
| `--seq_len 336` | 输入序列长度（默认 336，即 14 天） |
| `--learning_rate 0.001` | 学习率 |
| `--train_epochs 10` | 训练轮数 |

示例：

```bash
# 仅预测日前电价
python main.py --production --predict_date 2026-06-30 --dataset dayahead

# 仅预测实时电价
python main.py --production --predict_date 2026-06-30 --dataset realtime

# 使用 CPU 训练
python main.py --production --predict_date 2026-06-30 --cpu
```
