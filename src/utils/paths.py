import os
import sys
from pathlib import Path


def _sample_png_name(stem: str, sample_idx: int, rf_channel: int | tuple[int, int]) -> str:
    channels = (rf_channel,) if isinstance(rf_channel, int) else rf_channel
    rf_name = "_".join(f"RF{ch}" for ch in channels)
    return f"{stem}_{rf_name}_sample_{sample_idx:04d}.png"


def build_raw_sample_png_path(
    save_root: Path,
    *,
    filename: str,
    sample_idx: int,
    rf_channel: int | tuple[int, int],
) -> Path:
    """构造 raw 导图路径：<save_root>/<类别>/<源文件名>/<stem>_RF<ch>_sample_<idx:04d>.png。"""
    stem = Path(filename).stem
    return save_root / stem.split("_")[0] / stem / _sample_png_name(stem, sample_idx, rf_channel)


def build_sample_png_path(
    save_root: str | Path,
    drone_code: str,
    name_no_extension: str,
    sample_idx: int,
    rf_channel: int | tuple[int, int],
) -> str:
    """双通道对比图在文件名中同时标出 RF0 和 RF1。"""
    return os.path.join(save_root, drone_code, _sample_png_name(name_no_extension, sample_idx, rf_channel))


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


def default_h5_dir(
    feature: str, data_dir: str | None = None, *, rf_mode="normal", cleaned=False, fam_frame_policy="aligned",
    stft_shape: tuple[int, int] | None = None,
) -> str:
    parent = Path(data_dir or default_raw_data_dir()).parent
    suffix = f"_{rf_mode}" if rf_mode in ("reverse", "independent") else ""
    if cleaned:
        suffix += "_cleaned"
    if feature == "scf" and fam_frame_policy == "smooth":
        suffix += "_smooth"
    if feature == "stft" and stft_shape is not None and stft_shape != (1024, 1024):
        suffix += f"_{stft_shape[0]}x{stft_shape[1]}"
    return str(parent / f"DroneRFa_{feature}_16class{suffix}_h5")
