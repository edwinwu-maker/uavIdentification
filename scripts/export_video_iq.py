"""按 Final Manifest 从原始 DroneRFa MAT 无损提取图传 IQ，排除背景。

在仓库根目录运行，先抽样估算 gzip 无损压缩容量，去掉 --dry-run 开始导出。
中断后可加 --resume。旧版未压缩 H5 请保留在原目录，另选新目录导出。
  manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv
  python scripts/export_video_iq.py --data-dir /data/DroneRFa --cleaning-manifest "$manifest" --output-dir /data/DroneRFa_video_iq --dry-run
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.manifest import CleaningManifest, load_cleaning_manifest, validate_separate_dirs
from src.data.drone_rfa_io import count_paired_iq_samples
from src.data.labels import UAV_LABELS
from src.preprocess.stft import DEFAULT_SAMPLE_RATE
from src.utils.files import write_csv, write_json
from src.utils.paths import default_raw_data_dir


IQ_COMPRESSION = "gzip"
IQ_COMPRESSION_LEVEL = 3
IQ_CHUNK_LENGTH = 125_000
IQ_SHUFFLE = True


def iq_layout(length: int) -> dict:
    # 估算、正式写入和续跑校验必须使用同一配置。每块只包含一条切片的数据。
    return {
        "compression": IQ_COMPRESSION,
        "compression_opts": IQ_COMPRESSION_LEVEL,
        "shuffle": IQ_SHUFFLE,
        "chunks": (1, min(IQ_CHUNK_LENGTH, length)),
    }


@dataclass
class VideoFile:
    source: Path
    relative_path: Path
    attrs: dict
    metadata: dict[str, np.ndarray]
    dtypes: dict[str, np.dtype]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.metadata["labels"]), self.attrs["sample_length"]

    @property
    def iq_bytes(self) -> int:
        count, length = self.shape
        return count * length * sum(dtype.itemsize for dtype in self.dtypes.values())


def inspect_source(source: Path, manifest: CleaningManifest) -> VideoFile:
    length = manifest.sample_length
    if length is None:
        raise ValueError("Missing sample_length in independent manifest")
    with h5py.File(source, "r") as src:
        count = count_paired_iq_samples(src, sample_length=length)
        selected = manifest.selected_indices_for_file(source.name, {0: count, 1: count})
        # 一个文件内也可能随时间换路。仅检查实际导出的分量是否能无损共用一个数据集。
        dtypes = {}
        for component in ("I", "Q"):
            types = {src[f"RF{ch}_{component}"].dtype for ch, indices in selected.items() if indices}
            if len(types) != 1 or next(iter(types)).kind not in "fiu":
                raise ValueError(f"{source.name}: incompatible {component} dtypes {types}")
            dtypes[component] = types.pop()

    pairs = sorted((idx, ch) for ch, indices in selected.items() for idx in indices)
    label = manifest.file_labels[source.stem]
    metadata = {
        "labels": np.full(len(pairs), label, dtype="i8"),
        "source_sample_idx": np.array([idx for idx, _ in pairs], dtype="i8"),
        "rf_channel": np.array([ch for _, ch in pairs], dtype="i1"),
    }
    stat = source.stat()
    attrs = {
        "source_file": source.name,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "sample_length": length,
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "cleaning_manifest_sha256": manifest.sha256,
    }
    return VideoFile(source, Path(f"T{label:04b}") / f"{source.stem}.h5", attrs, metadata, dtypes)


def sample_chunk_sizes(item: VideoFile, idx: int, channel: int) -> tuple[int, int]:
    """在内存中压缩切片首、中、尾的完整块，返回 IQ 原始字节数和压缩字节数。"""
    length = item.shape[1]
    layout = iq_layout(length)
    width = layout["chunks"][1]
    count = length // width
    blocks = sorted({0, count // 2, count - 1})
    with (
        h5py.File(item.source, "r") as src,
        h5py.File("estimate.h5", "w", driver="core", backing_store=False) as trial,
    ):
        for key, dtype in item.dtypes.items():
            source = src[f"RF{channel}_{key}"]
            dataset = trial.create_dataset(key, shape=(len(blocks), width), dtype=dtype, **layout)
            for row, block in enumerate(blocks):
                start = idx * length + block * width
                dataset[row, :] = source[0, start:start + width]
        trial.flush()
        raw = sum(d.nbytes for d in trial.values())
        stored = sum(d.id.get_storage_size() for d in trial.values())
    return raw, stored


def estimate_compressed_size(files: list[VideoFile]) -> tuple[int, int]:
    """按机型和通道分别估算，按各组待写入的 IQ 原始字节数加权。"""
    groups = defaultdict(list)
    for item in files:
        label = int(item.metadata["labels"][0])
        for idx, ch in zip(item.metadata["source_sample_idx"], item.metadata["rf_channel"]):
            groups[label, int(ch)].append((item, int(idx)))

    rng = random.Random(42)
    estimate = 0.0
    sampled = 0
    for (_, channel), rows in tqdm(groups.items(), desc="抽样压缩", unit="组", disable=not groups):
        group_bytes = sum(item.iq_bytes // item.shape[0] for item, _ in rows)
        raw = stored = 0
        for item, idx in rng.sample(rows, min(3, len(rows))):
            original, compressed = sample_chunk_sizes(item, idx, channel)
            raw += original
            stored += compressed
            sampled += 1
        estimate += group_bytes * stored / raw
    return round(estimate), sampled


def validate_existing(path: Path, item: VideoFile) -> None:
    with h5py.File(path, "r") as h5:
        if not h5.attrs.get("complete") or any(h5.attrs.get(k) != v for k, v in item.attrs.items()):
            raise ValueError(f"Incomplete export or source/manifest mismatch: {path}")
        for key, dtype in item.dtypes.items():
            if key not in h5 or h5[key].shape != item.shape or h5[key].dtype != dtype:
                raise ValueError(f"Unexpected {key} layout: {path}")
            dataset = h5[key]
            if any(getattr(dataset, k) != v for k, v in iq_layout(item.shape[1]).items()):
                raise ValueError(f"{path} 的 {key} 压缩配置不匹配，请使用新的 --output-dir 重新导出")
        for key, values in item.metadata.items():
            if key not in h5 or h5[key].dtype != values.dtype or not np.array_equal(h5[key][:], values):
                raise ValueError(f"Unexpected {key} metadata: {path}")


@contextmanager
def temporary_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def export_one(item: VideoFile, path: Path) -> None:
    with (
        temporary_output(path) as pending,
        h5py.File(item.source, "r") as src,
        h5py.File(pending, "w") as dst,
    ):
        dst.attrs.update(item.attrs)
        for name, values in item.metadata.items():
            dst.create_dataset(name, data=values)
        # 项目的复数读取器会转换成 complex64。这里分别复制原始 I、Q，每次只加载一个分量的一行。
        length = item.attrs["sample_length"]
        for key, dtype in item.dtypes.items():
            output = dst.create_dataset(key, shape=item.shape, dtype=dtype, **iq_layout(length))
            pairs = zip(item.metadata["source_sample_idx"], item.metadata["rf_channel"])
            for row, (idx, ch) in enumerate(pairs):
                start = int(idx) * length
                output[row, :] = src[f"RF{ch}_{key}"][0, start:start + length]
        dst.attrs["complete"] = True


def make_index(files: list[VideoFile]) -> list[dict]:
    return [
        {
            "output_file": item.relative_path.as_posix(),
            "output_row_idx": row,
            "source_file": item.source.name,
            "source_sample_idx": int(idx),
            "rf_channel": int(item.metadata["rf_channel"][row]),
            "original_label": int(item.metadata["labels"][row]),
        }
        for item in files
        for row, idx in enumerate(item.metadata["source_sample_idx"])
    ]


def inspect_sources(root: Path, manifest: CleaningManifest) -> list[VideoFile]:
    file_ids = manifest.keep_file_ids(include_labels=set(UAV_LABELS))
    if not file_ids:
        raise ValueError("No retained UAV samples in cleaning manifest")
    sources = [root / f"{stem}.mat" for stem in sorted(file_ids)]
    missing = [p.name for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} required MAT files in {root}: {missing[:5]}")

    return [inspect_source(p, manifest) for p in tqdm(sources, desc="检查 MAT", unit="文件")]


def pending_files(dest: Path, files: list[VideoFile], resume: bool) -> list[VideoFile]:
    if dest.exists() and not dest.is_dir():
        raise NotADirectoryError(dest)
    expected = {dest / item.relative_path for item in files}
    existing = set(dest.rglob("*.h5"))
    if existing - expected:
        raise ValueError(f"Unexpected H5 in output directory: {min(existing - expected)}")
    if not resume and (existing or (dest / "manifest.csv").exists() or (dest / "dataset_summary.json").exists()):
        raise FileExistsError(f"Output already exists in {dest}. Use --resume or a new directory.")
    pending = []
    for item in files:
        path = dest / item.relative_path
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError(f"Unexpected output symlink: {path}")
        if path in existing:
            validate_existing(path, item)
        else:
            pending.append(item)
    return pending


def space_with_margin(size: int) -> int:
    return size + (size + 9) // 10


def report_space(pending: list[VideoFile], free: int, dry_run: bool) -> None:
    needed = sum(item.iq_bytes for item in pending)
    print(f"待写入 {len(pending)} 个文件，压缩前 {needed / 1e9:.3f} GB，磁盘可用 {free / 1e9:.3f} GB")
    if not pending or (not dry_run and free >= needed):
        return
    estimate, sampled = estimate_compressed_size(pending)
    # 建议值也要覆盖最大单文件的写入前检查，尤其是只剩一个文件时。
    recommended = space_with_margin(max(estimate, max(item.iq_bytes for item in pending)))
    print(f"抽样 {sampled} 条，预计压缩倍数 {needed / estimate:.2f}x，"
          f"待写入压缩 IQ 约 {estimate / 1e9:.3f} GB（不含 H5 元数据）")
    print(f"建议可用空间 {recommended / 1e9:.3f} GB（含 10% 余量），"
          f"{'警告：低于建议值' if free < recommended else '空间检查通过'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="按 Final Manifest 无损导出无人机图传 IQ，排除 T0000")
    parser.add_argument("--data-dir", type=Path, default=default_raw_data_dir(), help="原始 .mat 文件目录")
    parser.add_argument("--cleaning-manifest", type=Path, required=True, help="双通道最终清洗清单")
    parser.add_argument("--output-dir", type=Path, required=True, help="独立的图传 IQ 输出目录")
    parser.add_argument("--dry-run", action="store_true", help="检查源文件，在内存中抽样估算压缩容量，不写入数据")
    parser.add_argument("--resume", action="store_true", help="跳过校验通过且压缩配置一致的完整文件")
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    dest = args.output_dir.expanduser().resolve()
    validate_separate_dirs(root, dest)
    manifest = load_cleaning_manifest(args.cleaning_manifest, rf_mode="independent")
    index_path = dest / "manifest.csv"
    summary_path = dest / "dataset_summary.json"
    if manifest.path in (index_path.resolve(), summary_path.resolve()):
        raise ValueError("Input cleaning manifest conflicts with an output file")
    files = inspect_sources(root, manifest)
    pending = pending_files(dest, files, args.resume)

    rows = make_index(files)
    summary = {
        "cleaning_manifest_sha256": manifest.sha256,
        "sample_length": manifest.sample_length,
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "num_files": len(files),
        "num_samples": len(rows),
        "class_counts": Counter(f"T{r['original_label']:04b}" for r in rows),
        "channel_counts": Counter(str(r["rf_channel"]) for r in rows),
        "dtypes": {k: sorted({str(f.dtypes[k]) for f in files}) for k in ("I", "Q")},
        "iq_layout": iq_layout(files[0].shape[1]),
        "source_mat_bytes": sum(item.attrs["source_size"] for item in files),
        "iq_bytes": sum(item.iq_bytes for item in files),
    }
    channels = summary["channel_counts"]
    volume = next(p for p in (dest, *dest.parents) if p.exists())
    print(f"图传 {len(rows)} 条，CH0 {channels['0']}，CH1 {channels['1']}，共 {len(files)} 个文件")
    print(f"参与导出的源 MAT 共 {summary['source_mat_bytes'] / 1e9:.3f} GB（含双通道和未选切片）")
    print(f"I/Q 类型 {summary['dtypes']}，未压缩 IQ 共 {summary['iq_bytes'] / 1e9:.3f} GB")
    print(f"压缩配置 {IQ_COMPRESSION} {IQ_COMPRESSION_LEVEL} 级，Shuffle={IQ_SHUFFLE}，"
          f"Chunk={summary['iq_layout']['chunks']}")
    report_space(pending, shutil.disk_usage(volume).free, args.dry_run)
    if args.dry_run:
        return

    remaining = sum(item.shape[0] for item in pending)
    with tqdm(total=len(rows), initial=len(rows) - remaining, desc="导出图传 IQ", unit="条") as progress:
        for item in pending:
            required = space_with_margin(item.iq_bytes)
            free = shutil.disk_usage(volume).free
            if free < required:
                raise OSError(f"{item.relative_path} 写入前需预留 {required / 1e9:.3f} GB，"
                              f"可用 {free / 1e9:.3f} GB。释放空间后可用 --resume 续跑")
            export_one(item, dest / item.relative_path)
            progress.update(item.shape[0])
    summary["h5_bytes"] = sum((dest / item.relative_path).stat().st_size for item in files)
    summary["compression_ratio"] = summary["iq_bytes"] / summary["h5_bytes"]
    with temporary_output(index_path) as tmp:
        write_csv(tmp, rows, rows[0].keys())
    with temporary_output(summary_path) as tmp:
        write_json(tmp, summary)
    print(f"导出完成，H5 共 {summary['h5_bytes'] / 1e9:.3f} GB，"
          f"实际压缩倍数 {summary['compression_ratio']:.2f}x（含 H5 元数据），汇总文件 {summary_path}")


if __name__ == "__main__":
    main()
