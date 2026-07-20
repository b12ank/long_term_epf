import logging
from pathlib import Path
from datetime import datetime, timedelta
import dotenv
import os


def setup_logger(
    name: str = "main",
    level=logging.INFO,
    log_dir: str = "logs",
    retention_days: int = 15,
) -> logging.Logger:
    project_root = os.getenv("PROJECT_ROOT", ".")

    log_path = Path(os.path.join(project_root, log_dir))
    log_path.mkdir(parents=True, exist_ok=True)

    retention_days = int(os.getenv("LOG_RETENTION_DAYS", retention_days))

    today = datetime.now().strftime("%Y-%m-%d")
    log_file = log_path / f"{today}.log"
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    def _wrap_method(method):
        def wrapper(msg, *args, **kwargs):
            if 'stacklevel' not in kwargs:
                kwargs['stacklevel'] = 2
            return method(msg, *args, **kwargs)
        return wrapper

    for level in ['debug', 'info', 'warning', 'error', 'critical', 'exception']:
        setattr(logger, level, _wrap_method(getattr(logger, level)))

    try:
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        for old_file in log_path.glob("*.log"):
            try:
                file_date = datetime.strptime(old_file.stem, "%Y-%m-%d")
                if file_date < cutoff_date:
                    old_file.unlink()
                    logger.info(f"删除过期日志文件: {old_file.name}")
            except Exception:
                continue
    except Exception as e:
        logger.warning(f"日志清理失败: {e}")

    return logger
