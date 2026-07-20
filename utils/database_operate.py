import pymysql
from dotenv import load_dotenv
import os
import pandas as pd
from typing import List
from datetime import datetime, timedelta

from utils.logging_config import setup_logger

load_dotenv()
logger = setup_logger(__name__)


host = os.getenv('DB_HOST')
db = os.getenv('DB')
user = os.getenv('DB_USER')
password = os.getenv('DB_PWD')

model_name_mapping = {
    "prophet": "Prophet",
    "lightGBM": "LightGBM",
    "timesFM": "TimesFM",
    "iTransformer": "iTransformer",
    "switch_scheme_1": "switch_scheme_1",
    "switch_scheme_2": "switch_scheme_2",
    "fusion_Model": "fusion_model",
    "no_iTransformer_fusion_Model": "no_iTransformer_fusion_model"
}

def get_db_connection():
    try:
        connection = pymysql.connect(
            host=host,
            user=user,
            password=password,
            database=db,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        logger.info("成功连接到数据库")
        return connection
    except Exception as e:
        logger.error(f"连接数据库失败: {e}")
        raise

def close_db_connection(connection):
    try:
        if connection:
            connection.close()
            logger.info("数据库连接已关闭")
    except Exception as e:
        logger.error(f"关闭数据库连接失败: {e}")
        raise

def fetch_web_grid_data():
    """从数据库中获取电网数据，返回一个 DataFrame"""
    conn = get_db_connection()
    res = None
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT "
                "data_time as 时刻, "
                "price_dayahead as 日前电价, "
                "price_realtime as 实时电价, "
                "fcast_local_plant as 地方电厂总加预测值, "
                "fcast_tie_line as 联络线受电负荷预测值, "
                "fcast_wind as 风电总加预测值, "
                "fcast_solar as 光伏总加预测值, "
                "fcast_nuclear as 核电总加预测值, "
                "fcast_self_owned as 自备机组总加预测值, "
                "fcast_test_unit as 试验机组总加预测值, "
                "fcast_direct_load as 直调负荷预测值, "
                "fcast_bidding_space as 竞价空间预测值, "
                "fcast_new_energy as 新能源总加预测值, "
                "actual_local_plant as 地方电厂总加实际值, "
                "actual_tie_line as 联络线受电负荷实际值, "
                "actual_wind as 风电总加实际值, "
                "actual_solar as 光伏总加实际值, "
                "actual_nuclear as 核电总加实际值, "
                "actual_self_owned as 自备机组总加实际值, "
                "actual_test_unit as 试验机组总加实际值, "
                "actual_direct_load as 直调负荷实际值, "
                "actual_bidding_space as 竞价空间实际值, "
                "actual_new_energy as 新能源总加实际值 "
                "FROM epf_market_data;")
            res = cursor.fetchall()
    except Exception as e:
        logger.error(f"执行数据库操作失败: {e}")
    finally:
        close_db_connection(conn)
    res = pd.DataFrame(res)
    res['时刻'] = pd.to_datetime(res['时刻'])
    res.sort_values('时刻', inplace=True)
    return res

def save_forecast_result(forecast_results: pd.DataFrame, product_type: str, model_name: str):
    """将预测结果保存到数据库"""
    conn = None
    try:
        if not isinstance(forecast_results, pd.DataFrame):
            raise TypeError("forecast_results 必须是 pandas.DataFrame")

        if not isinstance(product_type, str) or not product_type.strip():
            raise ValueError("product_type 不能为空字符串")

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name 不能为空字符串")

        if forecast_results.empty:
            logger.warning("forecast_results 为空，跳过保存")
            return

        time_col = '时刻' if '时刻' in forecast_results.columns else 'time' if 'time' in forecast_results.columns else None
        value_col = '预测值' if '预测值' in forecast_results.columns else 'forecast_value' if 'forecast_value' in forecast_results.columns else None

        if time_col is None or value_col is None:
            raise ValueError("forecast_results 必须包含 ['时刻' 或 'time'] 与 ['预测值' 或 'forecast_value'] 列")

        cleaned_df = forecast_results[[time_col, value_col]].copy()
        cleaned_df.columns = ['forecast_time', 'forecast_value']

        cleaned_df['forecast_time'] = pd.to_datetime(cleaned_df['forecast_time'], errors='coerce')
        cleaned_df['forecast_value'] = pd.to_numeric(cleaned_df['forecast_value'], errors='coerce')

        invalid_mask = cleaned_df['forecast_time'].isna() | cleaned_df['forecast_value'].isna()
        if invalid_mask.any():
            invalid_count = int(invalid_mask.sum())
            raise ValueError(f"forecast_results 存在 {invalid_count} 条非法记录（时间或预测值为空/不可解析）")

        duplicated_count = int(cleaned_df.duplicated(subset=['forecast_time'], keep='last').sum())
        if duplicated_count > 0:
            logger.warning(f"检测到 {duplicated_count} 条重复 forecast_time，按最后一条覆盖")
            cleaned_df = cleaned_df.drop_duplicates(subset=['forecast_time'], keep='last')

        records = [
            (row.forecast_time.to_pydatetime(), product_type.strip(), model_name.strip(), float(row.forecast_value))
            for row in cleaned_df.itertuples(index=False)
        ]

        conn = get_db_connection()
        with conn.cursor() as cursor:
            sql = """
            INSERT INTO epf_forecast_result (forecast_time, product_type, model_name, forecast_value)
            VALUES (%s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE forecast_value = VALUES(forecast_value);
            """
            cursor.executemany(sql, records)

        conn.commit()
        logger.info(f"成功保存 {len(records)} 条预测结果到数据库")
    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception as rollback_err:
                logger.error(f"保存失败后回滚失败: {rollback_err}")
        logger.error(f"保存预测结果到数据库失败: {e}")
        raise
    finally:
        close_db_connection(conn)


def save_mlt_forecast_result(records, logger=None):
    """将中长期预测结果保存到 epf_mlt_forecast_result 表

    records: list of dicts with keys: forecast_time, forecast_value, product_type, horizon_days, model_name
    """
    if logger is None:
        logger = globals().get('logger')
    conn = None
    try:
        if not records:
            logger.warning("records 为空，跳过保存")
            return

        conn = get_db_connection()
        with conn.cursor() as cursor:
            sql = """
            INSERT INTO epf_mlt_forecast_result
                (forecast_time, forecast_value, product_type, horizon_days, model_name)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                forecast_value = VALUES(forecast_value),
                update_time = CURRENT_TIMESTAMP;
            """
            params = [
                (
                    r["forecast_time"].to_pydatetime() if hasattr(r["forecast_time"], "to_pydatetime") else r["forecast_time"],
                    float(r["forecast_value"]),
                    r["product_type"],
                    int(r["horizon_days"]),
                    r["model_name"],
                )
                for r in records
            ]
            cursor.executemany(sql, params)
        conn.commit()
        logger.info(f"成功保存 {len(records)} 条中长期预测结果到数据库")
    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception as rb_err:
                logger.error(f"回滚失败: {rb_err}")
        logger.error(f"保存中长期预测结果失败: {e}")
        raise
    finally:
        close_db_connection(conn)


def fetch_forecast_results(product_type='dayahead',
                           models=None,
                           start_time=None,
                           end_time=None) -> pd.DataFrame:
    """从数据库中获取预测结果，返回一个 DataFrame（time + 各模型列）"""

    if models is None:
        models = ['LightGBM', 'no_iTransformer_fusion_Model']

    if start_time is None:
        start_time = datetime.today().strftime("%Y-%m-%d") + ' 01:00:00'
    if end_time is None:
        end_time = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d") + ' 00:00:00'

    requested_models = [str(model).strip() for model in models if str(model).strip()]
    if not requested_models:
        return pd.DataFrame(columns=['time'])

    db_to_requested_model = {}
    db_model_names = []
    for requested_model in requested_models:
        db_model_name = model_name_mapping.get(requested_model, requested_model)
        db_model_names.append(db_model_name)
        if db_model_name not in db_to_requested_model:
            db_to_requested_model[db_model_name] = requested_model

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cursor:
            placeholders = ', '.join(['%s'] * len(db_model_names))
            sql = f"""
            SELECT forecast_time AS time, model_name, forecast_value
            FROM epf_forecast_result
            WHERE product_type = %s
              AND model_name IN ({placeholders})
              AND forecast_time >= %s
              AND forecast_time < %s
            ORDER BY forecast_time ASC;
            """
            params = [product_type, *db_model_names, start_time, end_time]
            cursor.execute(sql, params)
            rows = cursor.fetchall()

        if not rows:
            return pd.DataFrame(columns=['time'] + requested_models)

        res_df = pd.DataFrame(rows)
        res_df['time'] = pd.to_datetime(res_df['time'])
        res_df['model_name'] = res_df['model_name'].map(db_to_requested_model)

        wide_df = res_df.pivot_table(
            index='time',
            columns='model_name',
            values='forecast_value',
            aggfunc='last'
        ).reset_index()
        wide_df.columns.name = None

        for model in requested_models:
            if model not in wide_df.columns:
                wide_df[model] = pd.NA

        wide_df = wide_df[['time'] + requested_models]
        wide_df.sort_values('time', inplace=True)
        wide_df.set_index('time', inplace=True)
        return wide_df
    except Exception as e:
        logger.error(f"执行数据库操作失败: {e}")
        return pd.DataFrame(columns=['time'] + requested_models)
    finally:
        close_db_connection(conn)
