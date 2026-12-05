import logging
import sys
from logging.handlers import RotatingFileHandler

from sports_betting.common.config import get_settings


def setup_logging(name: str, level: int = logging.INFO) -> None:
    log_dir = get_settings().log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(log_dir / f"{name}.log", maxBytes=10_000_000, backupCount=5),
    ]
    root = logging.getLogger()
    root.setLevel(level)
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("httpx").setLevel(logging.WARNING)
