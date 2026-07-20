import sys
import subprocess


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

MODEL_CONFIGS = {
    "DLinear": {
        "label_len": 48, "batch_size": 32, "learning_rate": 0.001,
    },
}

ALIASES = {
    "dlinear": "DLinear",
}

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


def resolve_model_names(models):
    if isinstance(models, str):
        models = [models]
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
    if isinstance(datasets, str):
        datasets = [datasets]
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


def build_runpy_cmd(model_name, dataset_name, overrides):
    ds_config = DATASETS_CONFIG[dataset_name]
    cmd = [sys.executable, "-u", "run.py"]

    for k, v in COMMON_ARGS.items():
        cmd.extend([f"--{k}", str(v)])

    for k, v in ds_config.items():
        cmd.extend([f"--{k}", str(v)])

    actual_seq_len = overrides.get("seq_len", COMMON_ARGS["seq_len"])
    actual_pred_len = overrides.get("pred_len", ds_config["pred_len"])

    cmd.extend(["--model", model_name])
    cmd.extend(["--model_id", f"{dataset_name}_{actual_seq_len}_{actual_pred_len}"])
    cmd.extend(["--des", f"{dataset_name}_{model_name}"])

    for k, v in MODEL_CONFIGS[model_name].items():
        cmd.append(f"--{k}")
        if v is not True:
            cmd.append(str(v))

    for k, v in overrides.items():
        cmd.append(f"--{k}")
        if v is not True:
            cmd.append(str(v))

    return cmd
