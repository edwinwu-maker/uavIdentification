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
    """构造 raw 导图路径：<根目录>/<类别>/<源文件名>/<PNG 文件名>。

    样本索引至少补齐四位；仅拼接路径，不创建目录或写入图片。
    """
    stem = Path(filename).stem
    class_code = stem.split("_")[0]
    png_name = f"{stem}_RF{rf_channel}_sample_{sample_idx:04d}.png"
    return save_root / class_code / stem / png_name


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_raw_data_dir() -> str:
    """按平台返回 DroneRFa 原始 .mat 数据的默认目录。

    输出：
        仅返回路径，不检查目录是否存在，也不创建目录。
    """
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
