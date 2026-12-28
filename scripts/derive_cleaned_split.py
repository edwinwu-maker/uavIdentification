"""从原始文件划分派生清洗后的监督训练划分，保留原 train/val/test 归属。

在仓库根目录运行：
  python scripts/derive_cleaned_split.py --split-manifest outputs/splits/full_16class_seed42.csv \
    --cleaning-manifest outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv \
    --output outputs/splits/clean_seed42.csv
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cleaning.manifest import load_cleaning_manifest
from src.data.splits import _load_file_split_manifest
from src.utils.files import temporary_output, write_csv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="按 independent 清洗清单筛选原始文件划分，不重新抽样")
    parser.add_argument("--split-manifest", type=Path, required=True, help="清洗前的文件划分 CSV")
    parser.add_argument("--cleaning-manifest", type=Path, required=True, help="最终清洗清单 CSV")
    parser.add_argument("--output", type=Path, required=True, help="新建的文件划分 CSV")
    args = parser.parse_args(argv)
    output = args.output.expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite split manifest: {output}")

    manifest = load_cleaning_manifest(args.cleaning_manifest, rf_mode="independent")
    original = _load_file_split_manifest(args.split_manifest.expanduser(), manifest.file_labels, files_per_class=None)
    kept = {fid: manifest.file_labels[fid] for fid in manifest.keep_file_ids()}
    rows = [dict(file_id=fid, label=kept[fid], split=split) for fid, split in original.items() if fid in kept]
    with temporary_output(output) as pending:
        write_csv(pending, rows, ["file_id", "label", "split"])
        # 若某类只剩部分集合，沿用训练入口的严格检查，不能挪用其他集合的文件补齐。
        _load_file_split_manifest(pending, kept, files_per_class=None)
    print(f"{output} | 保留 {len(rows)}/{len(original)} 个文件 | {dict(Counter(r['split'] for r in rows))}")
    print(f"保留的原始标签 {sorted(set(kept.values()))}")


if __name__ == "__main__":
    main()
