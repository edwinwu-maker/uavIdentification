import csv
import hashlib
import json
import os
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py


@contextmanager
def temporary_output(path: Path):
    """在目标目录写临时文件，调用方关闭文件后再原子替换，异常时保留原文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def get_filename_with_suffix(file_path: str, suffix: str) -> str:
    """返回替换最后一个扩展名后的文件名（不含目录）。"""
    return os.path.splitext(os.path.basename(file_path))[0] + suffix


def list_files_by_suffix(directory: str, suffix: str) -> list[str]:
    """按文件名排序返回目录内指定后缀的文件路径列表（不递归）。"""
    return [
        file_path
        for filename in sorted(os.listdir(directory))
        if filename.endswith(suffix)
        and os.path.isfile(file_path := os.path.join(directory, filename))
    ]


def read_csv_records(path: str | Path, *, optional: bool = False) -> list[dict[str, str]]:
    """读取 UTF-8（兼容 BOM）CSV 为字典列表；optional=True 且文件不存在时返回空列表。"""
    csv_path = Path(path)
    if optional and not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8-sig") as file_obj:
        return list(csv.DictReader(file_obj))


def write_csv(path: str | Path, rows: list[dict[str, object]], fields) -> None:
    """按指定列顺序写出 CSV（自动创建父目录，空记录仍写表头）。"""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, payload: dict[str, object]) -> None:
    """以 UTF-8 缩进格式写出 JSON，禁止 NaN/Inf（自动创建父目录）。"""
    json_path = Path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2, allow_nan=False)


def compute_file_sha256(path: str | Path) -> str:
    """计算文件 SHA-256 十六进制指纹（优先使用释放 GIL 的 C 实现 file_digest）。"""
    with Path(path).open("rb") as file_obj:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(file_obj, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: file_obj.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


class H5FileHandleCache:
    """按路径有界 LRU 缓存并统一关闭只读 HDF5 句柄，防止大文件数触发 EMFILE。"""

    def __init__(self, *, rdcc_nbytes: int = 64 * 1024 * 1024, max_files: int | None = 64) -> None:
        if max_files is not None and max_files <= 0:
            raise ValueError("max_files must be positive or None")
        self._rdcc_nbytes = rdcc_nbytes
        self._max_files = max_files
        self._files: OrderedDict[str, h5py.File] = OrderedDict()

    def get(self, path: str | Path) -> h5py.File:
        key = str(path)
        file_obj = self._files.get(key)
        if file_obj is not None:
            self._files.move_to_end(key)
            return file_obj
        if self._max_files is not None and len(self._files) >= self._max_files:
            _, evicted = self._files.popitem(last=False)
            evicted.close()
        file_obj = h5py.File(key, "r", rdcc_nbytes=self._rdcc_nbytes)
        self._files[key] = file_obj
        return file_obj

    def close(self) -> None:
        for file_obj in self._files.values():
            file_obj.close()
        self._files.clear()

    def __getstate__(self) -> dict[str, object]:
        return {"_rdcc_nbytes": self._rdcc_nbytes, "_max_files": self._max_files, "_files": OrderedDict()}

    def __enter__(self) -> "H5FileHandleCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
