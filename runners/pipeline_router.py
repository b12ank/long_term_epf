from pipelines.sync_dataset_pipeline import run_sync_dataset_pipeline
from pipelines.train_pipeline import run_train_pipeline
from pipelines.production_pipeline import run_production_pipeline
from pipelines.publish_pipeline import run_publish_pipeline


def run_pipeline(params: dict):
    pipeline = params.get("pipeline")

    if pipeline == "sync_dataset":
        run_sync_dataset_pipeline(params)
    elif pipeline == "train":
        run_train_pipeline(params)
    elif pipeline == "production":
        run_production_pipeline(params)
    elif pipeline == "publish":
        run_publish_pipeline(params)
    else:
        raise ValueError(f"Unknown pipeline: {pipeline}")
