from datetime import date
import pandas as pd

from utils.logging_config import setup_logger
from utils.database_operate import save_mlt_forecast_result
from pipelines._experiment import run_production_experiment

logger = setup_logger(__name__)


def run_publish_pipeline(config: dict):
    predict_date = config.get("predict_date") or date.today().strftime("%Y-%m-%d")
    model_names = config.get("model", ["DLinear"])
    model_name = model_names[0] if isinstance(model_names, list) else model_names
    cpu = config.get("cpu", False)

    predict_dt = pd.Timestamp(predict_date)

    for dataset in ["dayahead", "realtime"]:
        logger.info(f"开始 {dataset} 预测: predict_date={predict_date}, model={model_name}")

        pred, timestamps = run_production_experiment(
            model_name, dataset, predict_date, cpu=cpu)

        records = [
            {
                "forecast_time": ts,
                "forecast_value": round(float(p), 4),
                "product_type": dataset,
                "horizon_days": int((pd.Timestamp(ts) - predict_dt).total_seconds() // 86400),
                "model_name": model_name,
            }
            for ts, p in zip(timestamps, pred)
        ]

        save_mlt_forecast_result(records, logger=logger)
        logger.info(f"{dataset} 预测结果已存入数据库，共 {len(records)} 条")

    logger.info("publish pipeline 执行完成")
