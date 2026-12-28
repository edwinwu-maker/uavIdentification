r"""按最终清洗清单导出图传检测 IQ，在仓库根目录运行：

manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv
python scripts/export_detection_iq.py --data-dir /data/DroneRFa --cleaning-manifest "$manifest" \
  --sample-type positive --output-dir /data/DroneRFa_detection_iq/positive
python scripts/export_detection_iq.py --data-dir /data/DroneRFa --cleaning-manifest "$manifest" \
  --sample-type negative --output-dir /data/DroneRFa_detection_iq/negative

按上述清单导出后的目录结构（仅列出部分 T 编码）：
/data/DroneRFa_detection_iq/
├── positive/                 # 图传
│   ├── manifest.csv
│   ├── dataset_summary.json
│   └── T0010/T0010_D00_S0000.h5
└── negative/                 # 负样本候选
    ├── manifest.csv
    ├── dataset_summary.json
    ├── T0000/T0000_D00_S0000.h5  # 背景
    └── T0010/T0010_D00_S0000.h5  # 图传对侧通道
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import signal
import sys
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import cached_property, partial
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.manifest import CleaningManifest, load_cleaning_manifest, validate_separate_dirs
from src.data.drone_rfa_io import (
    DEFAULT_IQ_READER, DEFAULT_SAMPLE_RATE, IQ_READERS, count_paired_iq_samples, read_iq_component,
)
from src.data.labels import BACKGROUND_LABEL, UAV_LABELS
from src.utils.files import temporary_output, write_csv, write_json
from src.utils.paths import default_raw_data_dir


IQ_CHUNK_LENGTH = 125_000
CHUNKS_PER_READ = 8


def iq_layout(length: int) -> dict:
    # 估算、正式写入和续跑校验必须使用同一配置。每块只包含一条切片的数据。
    return {
        "compression": "gzip",
        "compression_opts": 3,
        "shuffle": True,
        "chunks": (1, min(IQ_CHUNK_LENGTH, length)),
    }


@dataclass
class IqExportJob:
    source: Path
    label: int
    pairs: list[tuple[int, int]]  # 按原始切片号升序排列的 (source_sample_idx, rf_channel)
    attrs: dict
    dtypes: dict[str, np.dtype]
    iq_reader: str = DEFAULT_IQ_READER

    @cached_property
    def relative_path(self) -> Path:
        return Path(f"T{self.label:04b}") / f"{self.source.stem}.h5"

    @property
    def sample_type(self) -> str:
        return self.attrs.get("sample_type", "positive")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.pairs), self.attrs["sample_length"]

    @cached_property
    def sample_bytes(self) -> int:
        return self.attrs["sample_length"] * sum(dtype.itemsize for dtype in self.dtypes.values())

    @property
    def iq_bytes(self) -> int:
        return len(self.pairs) * self.sample_bytes

    def metadata(self) -> dict[str, np.ndarray]:
        indices, channels = zip(*self.pairs)
        return {
            "labels": np.full(len(self.pairs), self.label, dtype="i8"),
            "source_sample_idx": np.asarray(indices, dtype="i8"),
            "rf_channel": np.asarray(channels, dtype="i1"),
        }


def negative_pairs_by_file(manifest: CleaningManifest) -> dict[str, list[tuple[int, int]]]:
    """按原时间片配对。not_selected 也可能有图传，不能将所有未保留通道判负。"""
    pairs = defaultdict(list)
    for stem, channels in manifest.keep_indices_by_file_channel.items():
        label = manifest.file_labels[stem]
        for ch, indices in channels.items():
            for idx in indices:
                if label == BACKGROUND_LABEL:
                    pairs[stem].append((idx, ch))
                elif label in UAV_LABELS and (stem, 1 - ch, idx) in manifest.drop_keys:
                    pairs[stem].append((idx, 1 - ch))
    return {stem: sorted(rows) for stem, rows in pairs.items()}


def inspect_source(
    source: Path, manifest: CleaningManifest, iq_reader: str = DEFAULT_IQ_READER,
    negative_pairs: list[tuple[int, int]] | None = None,
) -> IqExportJob:
    length = manifest.sample_length
    if length is None:
        raise ValueError("Missing sample_length in independent manifest")
    with h5py.File(source, "r") as src:
        count = count_paired_iq_samples(src, sample_length=length)
        selected = manifest.selected_indices_for_file(source.name, {0: count, 1: count})
        pairs = negative_pairs if negative_pairs is not None else sorted(
            (idx, ch) for ch, indices in selected.items() for idx in indices
        )
        channels = {ch for _, ch in pairs}
        # 一个文件内也可能随时间换路。仅检查实际导出的分量是否能无损共用一个数据集。
        dtypes = {}
        for component in ("I", "Q"):
            types = {src[f"RF{ch}_{component}"].dtype for ch in channels}
            if len(types) != 1 or next(iter(types)).kind not in "fiu":
                raise ValueError(f"{source.name}: incompatible {component} dtypes {types}")
            dtypes[component] = types.pop()

    label = manifest.file_labels[source.stem]
    stat = source.stat()
    attrs = {
        "source_file": source.name,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "sample_length": length,
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "cleaning_manifest_sha256": manifest.sha256,
    }
    if negative_pairs is not None:
        attrs.update(
            sample_type="negative", detection_label=0,
            negative_source="background" if label == BACKGROUND_LABEL else "paired_opposite",
        )
    return IqExportJob(source, label, pairs, attrs, dtypes, iq_reader)


def copy_iq_row(
    source: h5py.Dataset, start: int, output: h5py.Dataset, row: int, buffer: np.ndarray, iq_reader: str,
) -> None:
    """从 start 开始复制一个分量，按目标行宽截断，避免跨切片或转为 complex64。"""
    length = output.shape[1]
    read = read_iq_component
    # 缓冲区容不下两个完整源块时，反复解压边界块的开销尤其大。缓存不跨行或分量。
    if (iq_reader == "auto" and length > buffer.size and source.chunks
            and source.chunks[1] * 2 > buffer.size and source.compression == "gzip"):
        read = partial(read_iq_component, boundary_chunk={})
    for left in range(0, length, buffer.size):
        batch = buffer[:length - left]
        read(source, start + left, batch, iq_reader=iq_reader)
        output[row, left:left + batch.size] = batch


def sample_chunk_sizes(item: IqExportJob, idx: int, channel: int) -> tuple[int, int]:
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
            buffer = np.empty(width, dtype=dtype)
            for row, block in enumerate(blocks):
                copy_iq_row(source, idx * length + block * width, dataset, row, buffer, item.iq_reader)
        trial.flush()
        raw = sum(d.nbytes for d in trial.values())
        stored = sum(d.id.get_storage_size() for d in trial.values())
    return raw, stored


def estimate_compressed_size(files: list[IqExportJob]) -> tuple[int, int]:
    """按机型和通道分别估算，按各组待写入的 IQ 原始字节数加权。"""
    groups = defaultdict(list)
    for item in files:
        for idx, ch in item.pairs:
            groups[item.label, ch].append((item, idx))

    rng = random.Random(42)
    estimate = 0.0
    sampled = 0
    for (_, channel), rows in tqdm(groups.items(), desc="抽样压缩", unit="组", disable=not groups):
        group_bytes = sum(item.sample_bytes for item, _ in rows)
        raw = stored = 0
        for item, idx in rng.sample(rows, min(3, len(rows))):
            original, compressed = sample_chunk_sizes(item, idx, channel)
            raw += original
            stored += compressed
            sampled += 1
        estimate += group_bytes * stored / raw
    return round(estimate), sampled


def validate_existing(path: Path, item: IqExportJob) -> None:
    with h5py.File(path, "r") as h5:
        if h5.attrs.get("sample_type", "positive") != item.sample_type:
            raise ValueError(f"正负样本不能共用输出目录：{path}")
        if not h5.attrs.get("complete") or any(h5.attrs.get(k) != v for k, v in item.attrs.items()):
            raise ValueError(f"Incomplete export or source/manifest mismatch: {path}")
        for key, dtype in item.dtypes.items():
            dataset = h5.get(key)
            if dataset is None or dataset.shape != item.shape or dataset.dtype != dtype:
                raise ValueError(f"Unexpected {key} layout: {path}")
            if any(getattr(dataset, k) != v for k, v in iq_layout(item.shape[1]).items()):
                raise ValueError(f"{path} 的 {key} 压缩配置不匹配，请使用新的 --output-dir 重新导出")
        for key, values in item.metadata().items():
            dataset = h5.get(key)
            if dataset is None or dataset.dtype != values.dtype or not np.array_equal(dataset[:], values):
                raise ValueError(f"Unexpected {key} metadata: {path}")


def export_one(item: IqExportJob, path: Path) -> None:
    with (
        temporary_output(path) as pending,
        h5py.File(item.source, "r") as src,
        h5py.File(pending, "w") as dst,
    ):
        dst.attrs.update(item.attrs)
        for name, values in item.metadata().items():
            dst.create_dataset(name, data=values)
        length = item.shape[1]
        channels = {ch for _, ch in item.pairs}
        for key, dtype in item.dtypes.items():
            inputs = {ch: src[f"RF{ch}_{key}"] for ch in channels}
            output = dst.create_dataset(key, shape=item.shape, dtype=dtype, **iq_layout(length))
            # 每个进程在当前分量的所有切片间复用缓冲区，I、Q 的类型可能不同。
            buffer = np.empty(min(length, CHUNKS_PER_READ * output.chunks[1]), dtype=dtype)
            for row, (idx, ch) in enumerate(item.pairs):
                copy_iq_row(inputs[ch], idx * length, output, row, buffer, item.iq_reader)
        dst.attrs["complete"] = True


def inspect_sources(
    root: Path, manifest: CleaningManifest, iq_reader: str, sample_type: str = "positive",
) -> list[IqExportJob]:
    negative = negative_pairs_by_file(manifest) if sample_type == "negative" else None
    file_ids = set(negative) if negative is not None else manifest.keep_file_ids(include_labels=set(UAV_LABELS))
    if not file_ids:
        raise ValueError(f"No {sample_type} samples in cleaning manifest")
    sources = [root / f"{stem}.mat" for stem in sorted(file_ids)]
    missing = [p.name for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} required MAT files in {root}: {missing[:5]}")

    return [
        inspect_source(p, manifest, iq_reader, negative[p.stem] if negative is not None else None)
        for p in tqdm(sources, desc="检查 MAT", unit="文件")
    ]


def pending_files(dest: Path, files: list[IqExportJob], resume: bool) -> list[IqExportJob]:
    if dest.exists() and not dest.is_dir():
        raise NotADirectoryError(dest)
    expected = {dest / item.relative_path for item in files}
    existing = set(dest.rglob("*.h5"))
    if existing - expected:
        raise ValueError(f"Unexpected H5 in output directory: {min(existing - expected)}")
    if not resume and (existing or (dest / "manifest.csv").exists() or (dest / "dataset_summary.json").exists()):
        raise FileExistsError(f"Output already exists in {dest}. Use --resume or a new directory.")
    # 仅剩报告时也不能跨模式覆盖。旧版正样本没有 sample_type 或负样本来源列。
    summary = dest / "dataset_summary.json"
    if summary.exists():
        report = json.loads(summary.read_text(encoding="utf-8"))
        if report.get("sample_type", "positive") != files[0].sample_type:
            raise ValueError(f"正负样本不能共用输出目录：{summary}")
    index = dest / "manifest.csv"
    if index.exists():
        with index.open(newline="", encoding="utf-8-sig") as f:
            negative = "negative_source" in next(csv.reader(f), [])
        if negative != (files[0].sample_type == "negative"):
            raise ValueError(f"正负样本不能共用输出目录：{index}")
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


def report_space(pending: list[IqExportJob], free: int, dry_run: bool) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 Final Manifest 无损导出图传检测的正样本或负样本候选 IQ")
    parser.add_argument("--data-dir", type=Path, default=default_raw_data_dir(), help="原始 .mat 文件目录")
    parser.add_argument("--cleaning-manifest", type=Path, required=True, help="双通道最终清洗清单")
    parser.add_argument("--output-dir", type=Path, required=True, help="独立的 IQ 输出目录，正负样本须分开")
    parser.add_argument("--sample-type", choices=("positive", "negative"), default="positive",
                        help="默认 positive 导出图传，negative 导出 T0000 双路和图传对侧明确 drop 的切片")
    parser.add_argument("--workers", type=int, default=1, help="同时导出的 MAT 文件数，默认 1（串行）")
    parser.add_argument("--iq-reader", choices=IQ_READERS, default=DEFAULT_IQ_READER,
                        help="默认 auto 尝试直接解压 MAT 的 gzip 块，h5py 始终使用常规读取")
    parser.add_argument("--dry-run", action="store_true", help="检查源文件，在内存中抽样估算压缩容量，不写入数据")
    parser.add_argument("--resume", action="store_true", help="跳过校验通过且压缩配置一致的完整文件")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    return args


def summarize(files: list[IqExportJob], manifest: CleaningManifest) -> dict:
    classes = Counter()
    channels = Counter()
    sources = Counter()
    for item in files:
        classes[f"T{item.label:04b}"] += len(item.pairs)
        channels.update(str(ch) for _, ch in item.pairs)
        if item.sample_type == "negative":
            sources[item.attrs["negative_source"]] += len(item.pairs)
    layout = iq_layout(files[0].shape[1])
    summary = {
        "cleaning_manifest_sha256": manifest.sha256,
        "sample_length": manifest.sample_length,
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "num_files": len(files),
        "num_samples": sum(classes.values()),
        "class_counts": classes,
        "channel_counts": channels,
        "dtypes": {k: sorted({str(f.dtypes[k]) for f in files}) for k in ("I", "Q")},
        "iq_layout": layout,
        "source_mat_bytes": sum(item.attrs["source_size"] for item in files),
        "iq_bytes": sum(item.iq_bytes for item in files),
    }
    name = "图传"
    if sources:
        name = "负样本候选"
        summary.update(sample_type="negative", negative_source_counts=sources)
        print(f"T0000 背景 {sources['background']} 条，图传对侧 {sources['paired_opposite']} 条")
    print(f"{name} {summary['num_samples']} 条，CH0 {channels['0']}，CH1 {channels['1']}，共 {len(files)} 个文件")
    print(f"参与导出的源 MAT 共 {summary['source_mat_bytes'] / 1e9:.3f} GB（含双通道和未选切片）")
    print(f"I/Q 类型 {summary['dtypes']}，未压缩 IQ 共 {summary['iq_bytes'] / 1e9:.3f} GB")
    print(f"压缩配置 {layout['compression']} {layout['compression_opts']} 级，"
          f"Shuffle={layout['shuffle']}，Chunk={layout['chunks']}")
    return summary


def can_start_export(item: IqExportJob, volume: Path, reserved: int = 0) -> bool:
    required = space_with_margin(item.iq_bytes)
    free = shutil.disk_usage(volume).free
    if free >= reserved + required:
        return True
    if reserved:
        return False  # 等在途文件完成后再按实际剩余空间判断。
    raise OSError(f"{item.relative_path} 写入前需预留 {required / 1e9:.3f} GB，"
                  f"可用 {free / 1e9:.3f} GB。释放空间后可用 --resume 续跑")


def export_parallel(pending: list[IqExportJob], dest: Path, volume: Path, workers: int, progress: tqdm) -> None:
    # Ctrl+C 由主进程处理，已开始的子任务可正常关闭 H5 并原子替换临时文件。
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"),
        initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN),
    ) as pool:
        # 只改变提交顺序，保留最终清单及汇总的原始顺序。
        jobs = iter(sorted(pending, key=lambda job: job.iq_bytes, reverse=True))
        item = next(jobs, None)
        active = {}
        try:
            while item is not None or active:
                while item is not None and len(active) < workers:
                    # 保守计入在途文件的全部预留量，磁盘紧张时自动降低并发。
                    reserved = sum(space_with_margin(job.iq_bytes) for job in active.values())
                    if not can_start_export(item, volume, reserved):
                        break
                    future = pool.submit(export_one, item, dest / item.relative_path)
                    active[future] = item
                    item = next(jobs, None)

                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    finished = active.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        raise RuntimeError(f"{finished.source.name} 导出失败：{exc}") from exc
                    progress.update(len(finished.pairs))
        finally:
            for future in active:
                future.cancel()


def export_pending(pending: list[IqExportJob], dest: Path, volume: Path, total: int, workers: int = 1) -> None:
    remaining = sum(len(item.pairs) for item in pending)
    with tqdm(total=total, initial=total - remaining, desc="导出 IQ", unit="条") as progress:
        workers = min(workers, len(pending))
        if sys.platform == "win32":
            workers = min(workers, 61)  # Windows 的 ProcessPoolExecutor 上限。
        if workers > 1:
            export_parallel(pending, dest, volume, workers, progress)
            return
        for item in pending:
            can_start_export(item, volume)
            export_one(item, dest / item.relative_path)
            progress.update(len(item.pairs))


def write_reports(dest: Path, files: list[IqExportJob], summary: dict) -> None:
    # 续跑时也从全部任务重建索引，包含先前完成的文件。
    rows = [
        {
            "output_file": item.relative_path.as_posix(),
            "output_row_idx": row,
            "source_file": item.source.name,
            "source_sample_idx": idx,
            "rf_channel": ch,
            "original_label": item.label,
            **{k: item.attrs[k] for k in ("detection_label", "negative_source") if k in item.attrs},
        }
        for item in files
        for row, (idx, ch) in enumerate(item.pairs)
    ]
    summary["h5_bytes"] = sum((dest / item.relative_path).stat().st_size for item in files)
    summary["compression_ratio"] = summary["iq_bytes"] / summary["h5_bytes"]
    summary_path = dest / "dataset_summary.json"
    with temporary_output(dest / "manifest.csv") as tmp:
        write_csv(tmp, rows, rows[0].keys())
    with temporary_output(summary_path) as tmp:
        write_json(tmp, summary)
    print(f"导出完成，H5 共 {summary['h5_bytes'] / 1e9:.3f} GB，"
          f"实际压缩倍数 {summary['compression_ratio']:.2f}x（含 H5 元数据），汇总文件 {summary_path}")


def main() -> None:
    args = parse_args()
    root = args.data_dir.expanduser().resolve()
    dest = args.output_dir.expanduser().resolve()
    validate_separate_dirs(root, dest)
    manifest = load_cleaning_manifest(args.cleaning_manifest, rf_mode="independent")
    if manifest.path in ((dest / "manifest.csv").resolve(), (dest / "dataset_summary.json").resolve()):
        raise ValueError("Input cleaning manifest conflicts with an output file")

    files = inspect_sources(root, manifest, args.iq_reader, args.sample_type)
    pending = pending_files(dest, files, args.resume)
    summary = summarize(files, manifest)
    volume = next(p for p in (dest, *dest.parents) if p.exists())
    report_space(pending, shutil.disk_usage(volume).free, args.dry_run)
    if not args.dry_run:
        export_pending(pending, dest, volume, summary["num_samples"], args.workers)
        write_reports(dest, files, summary)


if __name__ == "__main__":
    main()
