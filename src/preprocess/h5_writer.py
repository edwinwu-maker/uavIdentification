"""单通道和双通道特征 H5 的布局、属性和样本写入。"""

import h5py
import numpy as np

from src.cleaning.manifest import CleaningManifest
from src.preprocess.config import ScfConfig, StftConfig
from src.preprocess.stft import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_OUTPUT_FREQ_BINS,
    DEFAULT_OUTPUT_TIME_BINS,
    DEFAULT_WIN_LENGTH,
)


def initialize_h5(
    h5f: h5py.File, config: StftConfig | ScfConfig, num_samples: int, cleaning_manifest: CleaningManifest | None,
) -> None:
    feature = config.feature
    sample_length = config.sample_length
    height, width = (
        (DEFAULT_OUTPUT_FREQ_BINS, DEFAULT_OUTPUT_TIME_BINS)
        if isinstance(config, StftConfig)
        else (config.alpha_bins, config.f_bins)
    )
    channels = 2 if config.rf_mode == "dual" else 1
    h5f.create_dataset(feature, shape=(num_samples, channels, height, width), chunks=(1, 1, height, width), dtype="f4")
    h5f.create_dataset("labels", shape=(num_samples,), dtype="i8")
    h5f.create_dataset("source_sample_idx", shape=(num_samples,), dtype="i8")
    rf_shape = (num_samples, 2) if channels == 2 else (num_samples,)
    h5f.create_dataset("rf_channel", shape=rf_shape, dtype="i1")
    h5f.attrs["sample_length"] = int(sample_length)
    h5f.attrs["rf_mode"] = config.rf_mode
    if cleaning_manifest is not None:
        h5f.attrs["cleaning_manifest"] = cleaning_manifest.path.name
        h5f.attrs["cleaning_manifest_sha256"] = cleaning_manifest.sha256

    if isinstance(config, StftConfig):
        h5f.attrs["n_fft"] = DEFAULT_N_FFT
        h5f.attrs["win_length"] = DEFAULT_WIN_LENGTH
        h5f.attrs["hop_length"] = DEFAULT_HOP_LENGTH
        h5f.attrs["source_freq_bins"] = DEFAULT_N_FFT
        h5f.attrs["source_time_bins"] = sample_length // DEFAULT_HOP_LENGTH + 1
        h5f.attrs["output_freq_bins"] = DEFAULT_OUTPUT_FREQ_BINS
        h5f.attrs["output_time_bins"] = DEFAULT_OUTPUT_TIME_BINS
    else:
        h5f.attrs["segment_samples"] = int(config.segment_samples)
        h5f.attrs["segment_hop_samples"] = int(config.segment_hop_samples)
        h5f.attrs["fam_nfft"] = int(config.fam_nfft)
        h5f.attrs["fam_hop"] = int(config.fam_hop)
        h5f.attrs["alpha_range"] = np.asarray(config.alpha_range, dtype=np.float32)
        h5f.attrs["exclude_zero_alpha"] = not config.keep_zero_alpha
        h5f.attrs["dynamic_range_db"] = float(config.dynamic_range_db)
        h5f.attrs["normalization"] = "db_principal_zscore"


def write_samples(h5f, feature, start, values, label, rf_channel, sample_indices):
    rows = slice(start, start + len(sample_indices))
    data = h5f[feature]
    if data.shape[1] == 2:
        # 同一切片的两路特征共用一行，标签和原始编号仅在写 RF0 时记录。
        data[rows, rf_channel:rf_channel + 1] = values
        h5f["rf_channel"][rows, rf_channel] = rf_channel
        if rf_channel == 1:
            return
    else:
        data[rows] = values
        h5f["rf_channel"][rows] = rf_channel
    h5f["labels"][rows] = label
    h5f["source_sample_idx"][rows] = sample_indices


def write_axes(h5f, f_axis, alpha_axis):
    h5f.create_dataset("f_axis", data=f_axis)
    h5f.create_dataset("alpha_axis", data=alpha_axis)
