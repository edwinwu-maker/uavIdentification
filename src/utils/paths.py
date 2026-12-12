import os
import sys
from pathlib import Path


def build_raw_sample_png_path(
    save_root: Path,
    *,
    filename: str,
    sample_idx: int,
    rf_channel: int,
) -> Path:
    """构造 raw 导图路径：<save_root>/<类别>/<源文件名>/<stem>_RF<ch>_sample_<idx:04d>.png。"""
    stem = Path(filename).stem
    return save_root / stem.split("_")[0] / stem / f"{stem}_RF{rf_channel}_sample_{sample_idx:04d}.png"


def build_sample_png_path(
    save_root: str | Path,
    drone_code: str,
    name_no_extension: str,
    sample_idx: int,
    rf_channel: int,
) -> str:
    """构造 H5 导图路径：<save_root>/<drone_code>/<stem>_RF<ch>_sample_<idx:04d>.png。"""
    return os.path.join(save_root, drone_code, f"{name_no_extension}_RF{rf_channel}_sample_{sample_idx:04d}.png")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_raw_data_dir() -> str:
    """按平台返回 DroneRFa 原始 .mat 数据的默认目录（不检查存在性）。"""
    if os.name == "nt":
        return "F:/droneRFa"
    if sys.platform == "darwin":
        return os.path.expanduser("~/Desktop/dataset/droneRFa")
    return "/mnt/data/wurixin/DroneRFa"


def output_dir() -> Path:
    return project_root() / "outputs"


def log_dir() -> Path:
    return output_dir() / "logs"


def model_dir() -> Path:
    return output_dir() / "models"


def figures_dir() -> Path:
    return output_dir() / "figures"


def metrics_dir() -> Path:
    return output_dir() / "metrics"
