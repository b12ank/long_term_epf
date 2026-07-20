from pathlib import Path
from cli.parser import parse_args
from dotenv import load_dotenv
from yaml import safe_load, YAMLError
from runners.pipeline_router import run_pipeline


def _load_config(pipeline, config_path=None):
    if config_path:
        path = Path(config_path)
    else:
        path = Path("configs") / f"{pipeline}.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        try:
            return safe_load(f) or {}
        except YAMLError as e:
            print(f"Warning: failed to parse config {path}: {e}")
            return {}


def _merge_cli_overrides(args, config_dict, extra_args):
    merged = dict(config_dict)
    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None:
            merged[key] = value
    merged["pipeline"] = args.pipeline
    merged["_extra"] = extra_args
    return merged


if __name__ == "__main__":
    load_dotenv()
    args, extra_args = parse_args()
    config_dict = _load_config(args.pipeline, getattr(args, "config", None))
    merged_settings = _merge_cli_overrides(args, config_dict, extra_args)
    run_pipeline(merged_settings)
