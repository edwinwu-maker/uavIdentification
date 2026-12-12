import logging
import os
import shlex
import subprocess
import sys
from datetime import datetime

from src.utils.paths import log_dir


def log_current_command(target_logger) -> None:
    """在脚本启动时打印一次当前可复现命令行。"""
    parts = [sys.executable, *sys.argv]
    cmd = subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)
    target_logger.info("Command: %s", cmd, stacklevel=2)


def _has_handler(target_logger, kind: str, *, log_path: str | None = None) -> bool:
    for handler in target_logger.handlers:
        if getattr(handler, "_drone_rfa_kind", None) != kind:
            continue
        if kind == "file" and log_path is not None and getattr(handler, "baseFilename", None) != log_path:
            continue
        return True
    return False


def setup_logger():
    """初始化带控制台与按日滚动文件的单例 Logger，重复调用不叠加 Handler。"""
    inst = logging.getLogger("DroneRFa")
    inst.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-6s | %(filename)s:%(lineno)-4d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not _has_handler(inst, "console"):
        console = logging.StreamHandler()
        console._drone_rfa_kind = "console"
        console.setLevel(logging.INFO)
        console.setFormatter(fmt)
        inst.addHandler(console)

    log_path = log_dir() / f"{datetime.now().strftime('%Y%m%d')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not _has_handler(inst, "file", log_path=str(log_path)):
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler._drone_rfa_kind = "file"
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        inst.addHandler(file_handler)
    return inst


logger = setup_logger()
