import argparse
import subprocess
import sys

# === 数据集专属配置 ===
DATASETS_CONFIG = {
    "dayahead": {
        "data_path": "shandong_pmos_hourly.csv",
        "target": "日前电价",
        "enc_in": 11,
        "dec_in": 11,
        "c_out": 11,
        "pred_len": 168,
    },
    "realtime": {
        "data_path": "shandong_pmos_hourly.csv",
        "target": "实时电价",
        "enc_in": 11,
        "dec_in": 11,
        "c_out": 11,
        "pred_len": 192,
    }
}

# === 模型专属默认参数 ===
MODEL_CONFIGS = {
    "DLinear": {
        "label_len": 48, "batch_size": 32, "learning_rate": 0.001,
    },
}

# === 忽略大小写的别名 ===
ALIASES = {
    "dlinear": "DLinear",
}

# === 基础通用参数 (移除了 pred_len) ===
COMMON_ARGS = {
    "task_name": "long_term_forecast",
    "is_training": 1,
    "root_path": "./dataset/",
    "data": "custom",
    "features": "MS",
    "freq": "h",
    "seq_len": 336,
    "itr": 1,
}

# === 命令行参数解析 ===
parser = argparse.ArgumentParser(description="Run electricity price forecasting experiments")
parser.add_argument("--model", nargs="+", default=["all"],
                    help="Model(s) to run (default: all)")
parser.add_argument("--dataset", nargs="+", default=["all"],
                    help="Dataset(s) to run: dayahead, realtime, or 'all' (default: all)")
parser.add_argument("--cpu", action="store_true", help="Force CPU (adds --no_use_gpu)")
parser.add_argument("--production", action="store_true", help="Production mode: train on all data, predict forward")
parser.add_argument("--predict_date", type=str, default=None, help="Cutoff date for training data, e.g. 2026-07-12")
args, extra_args = parser.parse_known_args()


def resolve_model_names(models):
    expanded = []
    for m in models:
        if m.lower() == "all":
            expanded.extend(MODEL_CONFIGS.keys())
        elif m in MODEL_CONFIGS:
            expanded.append(m)
        elif m.lower() in ALIASES:
            expanded.append(ALIASES[m.lower()])
        else:
            available = ", ".join(MODEL_CONFIGS.keys())
            print(f"Error: unknown model '{m}'. Available: all, {available}")
            sys.exit(1)
    return list(dict.fromkeys(expanded))


def resolve_datasets(datasets):
    expanded = []
    for d in datasets:
        if d.lower() == "all":
            expanded.extend(DATASETS_CONFIG.keys())
        elif d.lower() in DATASETS_CONFIG:
            expanded.append(d.lower())
        else:
            available = ", ".join(DATASETS_CONFIG.keys())
            print(f"Error: unknown dataset '{d}'. Available: all, {available}")
            sys.exit(1)
    return list(dict.fromkeys(expanded))


def parse_extra_overrides(extra_args):
    overrides = {}
    i = 0
    while i < len(extra_args):
        if extra_args[i].startswith("--"):
            key = extra_args[i][2:]
            if i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
                overrides[key] = extra_args[i + 1]
                i += 2
            else:
                overrides[key] = True
                i += 1
        else:
            i += 1
    return overrides


# 解析参数
selected_models = resolve_model_names(args.model)
selected_datasets = resolve_datasets(args.dataset)
overrides = parse_extra_overrides(extra_args)

if args.cpu:
    overrides["no_use_gpu"] = True

if args.production:
    overrides["production"] = True
    if args.predict_date is not None:
        overrides["predict_date"] = args.predict_date
    # 生产模式默认只跑 DLinear
    if args.model == ["all"]:
        selected_models = ["DLinear"]

# === 双重循环：遍历数据集与模型 ===
for dataset_name in selected_datasets:
    ds_config = DATASETS_CONFIG[dataset_name]

    for model_name in selected_models:
        cmd = [sys.executable, "-u", "run.py"]

        # 1. 注入通用参数
        for k, v in COMMON_ARGS.items():
            cmd.extend([f"--{k}", str(v)])

        # 2. 注入当前数据集专属参数
        for k, v in ds_config.items():
            cmd.extend([f"--{k}", str(v)])

        # 3. 动态计算 model_id (考虑到用户可能通过命令行强制覆盖 seq_len 或 pred_len)
        actual_seq_len = overrides.get("seq_len", COMMON_ARGS["seq_len"])
        actual_pred_len = overrides.get("pred_len", ds_config["pred_len"])

        cmd.extend(["--model", model_name])
        cmd.extend(["--model_id", f"{dataset_name}_{actual_seq_len}_{actual_pred_len}"])
        cmd.extend(["--des", f"{dataset_name}_{model_name}"])

        # 4. 注入模型专属配置
        for k, v in MODEL_CONFIGS[model_name].items():
            cmd.append(f"--{k}")
            if v is not True:
                cmd.append(str(v))

        # 5. 注入命令行额外的覆盖参数
        for k, v in overrides.items():
            cmd.append(f"--{k}")
            if v is not True:
                cmd.append(str(v))

        # 打印并执行
        print(f"\n{'=' * 65}")
        print(f"  Running: Dataset = {dataset_name} | Model = {model_name} | Pred Len = {actual_pred_len}")
        print(f"{'=' * 65}\n")

        subprocess.run(cmd, check=False)