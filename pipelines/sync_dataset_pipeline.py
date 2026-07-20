from pathlib import Path
from utils.logging_config import setup_logger
from utils.database_operate import fetch_web_grid_data

logger = setup_logger(__name__)

def run_sync_dataset_pipeline(config=None):
    from dotenv import load_dotenv
    import os
    load_dotenv()

    try:
        PROJECT_ROOT = Path(__file__).parent.parent
        DATA_SET_NAME = os.getenv("DATA_SET_NAME", "dataset/shandong_pmos_hourly.xlsx")

        dataset_path = Path(DATA_SET_NAME)
        base_path = dataset_path.parent / dataset_path.stem

        CSV_DATASET_PATH = PROJECT_ROOT / f"{base_path}.csv"
        XLSX_DATASET_PATH = PROJECT_ROOT / f"{base_path}.xlsx"

        CSV_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        XLSX_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

        temp_result_path = PROJECT_ROOT / "data" / "temp_dataset.csv"
        temp_result_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"开始同步数据集")
        data = fetch_web_grid_data()

        if data is None or len(data) == 0:
            raise ValueError("从数据库获取的数据为空")

        logger.info(f"获取数据成功，行数: {len(data)}, 列数: {len(data.columns)}")

        data.to_csv(temp_result_path, index=False, encoding='gbk')
        logger.info(f"已保存临时文件: {temp_result_path}")

        try:
            data.to_excel(XLSX_DATASET_PATH, index=False, engine='openpyxl')
            logger.info(f"已保存 Excel 文件: {XLSX_DATASET_PATH}")
        except Exception as exc:
            logger.error(f"保存 Excel 文件失败: {exc}")
            raise

        try:
            data.to_csv(CSV_DATASET_PATH, index=False, encoding='gbk')
            logger.info(f"已保存 CSV 文件: {CSV_DATASET_PATH}")
        except Exception as exc:
            logger.error(f"保存 CSV 文件失败: {exc}")
            raise

        try:
            if temp_result_path.exists():
                temp_result_path.unlink()
                logger.info(f"已删除临时文件: {temp_result_path}")
        except Exception as exc:
            logger.warning(f"删除临时文件失败: {exc}")

        logger.info(f"数据集同步完成")
        return str(XLSX_DATASET_PATH)

    except Exception as exc:
        logger.error(f"同步数据集过程中出错: {exc}")
        raise
