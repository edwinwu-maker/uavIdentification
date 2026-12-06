"""Shared helpers for converting DroneRFa .mat files into feature .h5 files."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.data.cleaning_manifest import CleaningManifest
from src.data.drone_rfa_io import select_mat_files
from src.utils.logger import logger

__all__ = ["run_precompute_batch"]


def run_precompute_batch(
    data_dir: str,
    output_dir: str,
    *,
    process_one_mat: Callable[..., tuple[str, int]],
    process_kwargs: dict[str, Any] | None = None,
    max_files: int | None = None,
    files_per_class: int | None = None,
    include_labels: list[int] | tuple[int, ...] | set[int] | None = None,
    cleaning_manifest: CleaningManifest | None = None,
    log_label: str,
) -> tuple[int, int]:
    """
    Run the shared .mat-to-.h5 batch loop and return file/sample counts.

    process_one_mat: Callable[..., tuple[str, int]]:传入一个回调函数, 返回(字符串占位, 当前文件样本数量)
    process_kwargs: 传给 process_one_mat 的自定义参数字典
    cleaning_manifest: 可选清洗清单；提供时仅处理清单中包含 keep 样本的 .mat 文件
    log_label:日志文案后缀
    """

    mat_files = select_mat_files(
        data_dir,
        max_files=max_files,
        files_per_class=files_per_class,
        include_labels=include_labels,
    )
    logger.info("Found %d .mat files in %s", len(mat_files), data_dir)

    call_kwargs = dict(process_kwargs or {})
    if cleaning_manifest is not None:
        allowed_labels = None if include_labels is None else {int(label) for label in include_labels}
        expected_keep_ids = cleaning_manifest.keep_file_ids(include_labels=allowed_labels)
        available_ids = {Path(mat_file).stem for mat_file in mat_files}
        # 仅在不做数量截断（max_files/files_per_class 为 None）时要求清单中所有 keep 文件存在。
        if max_files is None and files_per_class is None:
            missing_keep = sorted(expected_keep_ids - available_ids)
            if missing_keep:
                raise FileNotFoundError(
                    f"Cleaning manifest references missing .mat files ({len(missing_keep)}): "
                    f"{missing_keep[:5]}"
                )
        zero_keep_skipped = sum(
            1
            for mat_file in mat_files
            if Path(mat_file).stem in cleaning_manifest.manifest_file_ids
            and Path(mat_file).stem not in expected_keep_ids
        )
        unlisted_skipped = sum(
            1
            for mat_file in mat_files
            if Path(mat_file).stem not in cleaning_manifest.manifest_file_ids
        )
        mat_files = [mat_file for mat_file in mat_files if Path(mat_file).stem in expected_keep_ids]
        if not mat_files:
            raise ValueError("No .mat files remain after cleaning manifest filtering")
        logger.info(
            "Cleaning manifest filter (%s): %d files kept, %d zero-keep skipped, %d unlisted skipped",
            cleaning_manifest.path.name,
            len(mat_files),
            zero_keep_skipped,
            unlisted_skipped,
        )
        call_kwargs["cleaning_manifest"] = cleaning_manifest

    logger.info("Output directory: %s", output_dir)

    total_samples = 0
    for mat_file in tqdm(mat_files, desc="Processing .mat files"):
        _, num_samples = process_one_mat(
            os.path.join(data_dir, mat_file),
            output_dir,
            **call_kwargs,
        )
        total_samples += num_samples

    logger.info("All done. %d files -> %d %s", len(mat_files), total_samples, log_label)
    return len(mat_files), total_samples
