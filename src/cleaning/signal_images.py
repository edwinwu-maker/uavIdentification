"""为独立诊断盲审绘制 CH0 时频图，输出仅由盲审编号命名。"""

from itertools import groupby
from operator import itemgetter
from pathlib import Path
import re

import h5py
import numpy as np
import torch

from src.data.h5_schema import read_h5_metadata
from src.preprocess.stft import clip_scale_and_pool_stft
from src.utils.plot import import_pyplot


def render_signal_images(
    data_dir: Path,
    output_dir: Path,
    rows: list[dict],
    *,
    expected_rf_channel: int | None = 0,
) -> None:
    """按文件核对五项样本身份，横轴使用模型输入的 512 个频率 bin。"""
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    ids = [row["blind_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in ids):
        raise ValueError("盲审编号重复或格式无效")

    plt = import_pyplot(False)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    try:
        heatmap = ax.imshow(
            np.zeros((512, 512)), cmap="jet", vmin=-3, vmax=3,
            origin="lower", aspect="auto", interpolation="nearest",
        )
        ticks = [*range(0, 512, 64), 511]
        ax.set(xlabel="Frequency bin", ylabel="Time bin", xticks=ticks, yticks=ticks)
        fig.colorbar(heatmap, ax=ax, label="Normalized power (z-score)")
        fig.tight_layout()

        by_file = itemgetter("source_file")
        for filename, group in groupby(sorted(rows, key=by_file), key=by_file):
            if Path(filename).name != filename or not filename.endswith(".h5"):
                raise ValueError(f"非法 H5 文件名 {filename}")
            with h5py.File(data_dir / filename, "r") as h5:
                meta = read_h5_metadata(h5, "stft", require_indices=True)
                if h5["stft"].shape[2:] not in ((512, 512), (1024, 1024)):
                    raise ValueError(f"不支持的 STFT 尺寸 {h5['stft'].shape}")
                for row in group:
                    idx = int(row["source_row_idx"])
                    row_channel = int(row["rf_channel"])
                    channel_ok = (
                        row_channel in (0, 1)
                        if expected_rf_channel is None
                        else row_channel == expected_rf_channel
                    )
                    if not (
                        0 <= idx < len(meta.labels)
                        and channel_ok
                        and meta.rf_channels[idx] == row_channel
                        and meta.labels[idx] == int(row["original_label"])
                        and meta.source_indices[idx] == int(row["source_sample_idx"])
                    ):
                        raise ValueError(f"RF{row_channel} 样本身份不匹配 {filename} row={idx}")
                    # 复用模型截断与池化，恢复到 z-score 单位后使用审核图固定色阶。
                    raw = torch.from_numpy(h5["stft"][idx])
                    stft = clip_scale_and_pool_stft(raw, 512, inplace=True)[0].mul_(5)
                    heatmap.set_data(stft.numpy().T)
                    fig.savefig(image_dir / f"{row['blind_id']}.png", pil_kwargs={"compress_level": 1})
    finally:
        plt.close(fig)
