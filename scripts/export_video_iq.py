"""按 Final Manifest 从原始 DroneRFa MAT 无损提取图传 IQ，排除背景。

在仓库根目录运行，先检查所需空间，去掉 --dry-run 开始导出。中断后可加 --resume。
  manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv
  python scripts/export_video_iq.py --data-dir /data/DroneRFa --cleaning-manifest "$manifest" --output-dir /data/DroneRFa_video_iq --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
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


def validate_existing(path: Path, item: VideoFile) -> None:
    with h5py.File(path, "r") as h5:
        if not h5.attrs.get("complete") or any(h5.attrs.get(k) != v for k, v in item.attrs.items()):
            raise ValueError(f"Incomplete export or source/manifest mismatch: {path}")
        for key, dtype in item.dtypes.items():
            if key not in h5 or h5[key].shape != item.shape or h5[key].dtype != dtype:
                raise ValueError(f"Unexpected {key} layout: {path}")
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
            output = dst.create_dataset(key, shape=item.shape, dtype=dtype)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="按 Final Manifest 无损导出无人机图传 IQ，排除 T0000")
    parser.add_argument("--data-dir", type=Path, default=default_raw_data_dir(), help="原始 .mat 文件目录")
    parser.add_argument("--cleaning-manifest", type=Path, required=True, help="双通道最终清洗清单")
    parser.add_argument("--output-dir", type=Path, required=True, help="独立的图传 IQ 输出目录")
    parser.add_argument("--dry-run", action="store_true", help="检查源文件并估算容量，不写入数据")
    parser.add_argument("--resume", action="store_true", help="跳过校验通过的完整文件")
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
        "iq_bytes": sum(item.iq_bytes for item in files),
    }
    channels = summary["channel_counts"]
    volume = next(p for p in (dest, *dest.parents) if p.exists())
    free = shutil.disk_usage(volume).free
    needed = sum(item.iq_bytes for item in pending)
    print(f"图传 {len(rows)} 条，CH0 {channels['0']}，CH1 {channels['1']}，共 {len(files)} 个文件")
    print(f"I/Q 类型 {summary['dtypes']}，未压缩 IQ 共 {summary['iq_bytes'] / 1e9:.3f} GB")
    print(f"待写入 {len(pending)} 个文件，IQ 至少需要 {needed / 1e9:.3f} GB，可用 {free / 1e9:.3f} GB")
    if free < needed:
        if args.dry_run:
            print("警告：剩余空间不足")
        else:
            raise OSError(f"Insufficient disk space in {volume}")
    if args.dry_run:
        return

    remaining = sum(item.shape[0] for item in pending)
    with tqdm(total=len(rows), initial=len(rows) - remaining, desc="导出图传 IQ", unit="条") as progress:
        for item in pending:
            export_one(item, dest / item.relative_path)
            progress.update(item.shape[0])
    summary["h5_bytes"] = sum((dest / item.relative_path).stat().st_size for item in files)
    with temporary_output(index_path) as tmp:
        write_csv(tmp, rows, rows[0].keys())
    with temporary_output(summary_path) as tmp:
        write_json(tmp, summary)
    print(f"导出完成，汇总文件 {summary_path}")


if __name__ == "__main__":
    main()
