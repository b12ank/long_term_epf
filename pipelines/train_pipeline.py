import subprocess

from pipelines._shared import (
    resolve_model_names,
    resolve_datasets,
    parse_extra_overrides,
    build_runpy_cmd,
)


def run_train_pipeline(config: dict):
    selected_models = resolve_model_names(config.get("model", ["all"]))
    selected_datasets = resolve_datasets(config.get("dataset", ["all"]))
    extra = config.get("_extra", [])
    overrides = parse_extra_overrides(extra)

    if config.get("cpu"):
        overrides["no_use_gpu"] = True

    for dataset_name in selected_datasets:
        for model_name in selected_models:
            print(f"\n{'=' * 65}")
            print(f"  Training: Dataset = {dataset_name} | Model = {model_name}")
            print(f"{'=' * 65}\n")

            cmd = build_runpy_cmd(model_name, dataset_name, overrides)
            subprocess.run(cmd, check=False)
