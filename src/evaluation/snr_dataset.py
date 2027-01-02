"""从 V2 物理样本生成独立审核包，复核后回到原始 IQ 计算功率。"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.detection_iq_splits import SPLIT_NAMES, load_detection_iq_splits
from src.utils.files import compute_file_sha256, read_csv_records, write_csv, write_json
from src.utils.plot import import_pyplot

from . import snr_review
from .snr_estimation import Grid, MAX_SPREAD_DB, measure, spectrum, validate_regions
from .snr_noise import MIN_SNR_DB
from .snr_parallel import run_jobs, worker_pool

STRATA = ("model_code", "distance", "rf_channel")


def sample_key(row):
    return row["source_file"], int(row["source_sample_idx"]), int(row["rf_channel"])


class EvaluationData:
    """只保留索引，逐条读取 IQ。归档行号可能变化，所有结果按物理键连接。"""

    def __init__(self, dataset: DetectionIQDataset, split_dir: Path):
        subsets = load_detection_iq_splits(dataset, split_dir)
        self.dataset = dataset
        self.sample_rate = dataset.sample_rate
        self.split_sha256 = compute_file_sha256(split_dir / "split_summary.json")
        files = {r["source_file"]: r for r in read_csv_records(split_dir / "file_split.csv")}
        self.rows = {}
        self.indices = {}
        for split, subset in zip(SPLIT_NAMES, subsets):
            rows = []
            for i in subset.indices:
                s = dataset.index[i]
                row = dict(
                    source_file=s.source_file, source_sample_idx=s.source_sample_idx, rf_channel=s.rf_channel,
                    split=split, model_code=f"T{s.original_label:04b}",
                    distance=files[s.source_file]["distance"] or "unknown",
                    detection_label=s.detection_label, negative_source=s.negative_source or "",
                )
                rows.append(row)
                self.indices[sample_key(row)] = i
            self.rows[split] = sorted(rows, key=sample_key)

    def read_iq(self, row):
        return self.dataset[self.indices[sample_key(row)]][0].numpy()


def review_selection(data, split, pilot, *, legacy=False):
    rows = [r for r in data.rows[split] if r["detection_label"]]
    rng = random.Random(42)
    if pilot:
        if split != "train":
            raise ValueError("Pilot must use train")
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            group = tuple(row[k] for k in STRATA)
            groups[group][row["source_file"]].append(row)
        rows = []
        for group in sorted(groups):
            files = groups[group]
            # 先均匀抽文件，再抽窗，避免长文件更易入选。
            rows.append(rng.choice(files[rng.choice(sorted(files))]))
    # 抽样沿用旧种子，仅更换展示顺序和盲号，便于独立重标后按物理键配对。
    if not legacy:
        rng = random.Random(snr_review.VERSION)
    rng.shuffle(rows)
    prefix = "S" if legacy else "M"
    return [dict(blind_id=f"{prefix}{i:05d}", **row) for i, row in enumerate(rows, 1)]


def _save_records(path, rows):
    output = []
    for row in rows:
        out = row.copy()
        for key in ("band_hz", "on_s", "off_s"):
            out[key] = json.dumps(row.get(key, []), allow_nan=False, separators=(",", ":"))
        if "quality_flags" in row:
            out["quality_flags"] = json.dumps(row["quality_flags"], separators=(",", ":"))
        output.append(out)
    write_csv(path, output, list(dict.fromkeys(k for row in output for k in row)))


def _prepare_sample(data, job):
    row, public = job
    spec = spectrum(data.read_iq(row), data.sample_rate)
    return snr_review.write_review_sample(public, row["blind_id"], spec)


def _manual_metadata(data, split, pilot, rows, mapping):
    return dict(review_mode=snr_review.VERSION, split=split, pilot=pilot, split_sha256=data.split_sha256,
                num_samples=len(rows), mapping_sha256=compute_file_sha256(mapping),
                rules=snr_review.review_rules(data.sample_rate, data.dataset.sample_length),
                snr_definition="人工选取的代表性活动片段带内 SNR")


def prepare(data, split, pilot, output, *, workers=1):
    rows = review_selection(data, split, pilot)
    if not rows:
        raise ValueError(f"No positive samples in {split}")
    mapping = output / "private/sample_mapping.csv"
    write_csv(mapping, rows, rows[0].keys())
    public = output / "public"
    public.mkdir()
    with worker_pool(data, workers) as pool:
        digests = run_jobs(data, _prepare_sample, [(row, public) for row in rows], "生成盲审预览", pool)
    meta = _manual_metadata(data, split, pilot, rows, mapping)
    meta["package_id"] = snr_review.package_id(meta, digests)
    snr_review.write_review_page(public, [r["blind_id"] for r in rows], meta["package_id"], meta["rules"])
    write_json(output / "summary.json", meta)


def _read_review(path, package_id, rows, *, legacy):
    review = {}
    for row in read_csv_records(path):
        blind = row["blind_id"]
        if row["package_id"] != package_id or blind in review:
            raise ValueError(f"Wrong package or duplicate blind ID: {blind}")
        if legacy and row["decision"] == "snr":
            row["decision"] = "confirmed"
        if legacy and row["decision"] == "sinr":
            raise ValueError(f"{blind}: 旧版 SINR 需重新审核，请将 CSV 导入新版页面后确认选区或标为不可估")
        if row["decision"] not in ("confirmed", "unavailable"):
            raise ValueError(f"{blind}: pending or unknown decision")
        review[blind] = row
    if set(review) != {row["blind_id"] for row in rows}:
        raise ValueError("Review IDs must exactly match the review package")
    return review


def _review_counts(records):
    confirmed = sum(r["decision"] == "confirmed" for r in records)
    unstable = sum("unstable_background" in r["quality_flags"] for r in records)
    stable = confirmed - unstable
    eligible = sum(r["eligible"] for r in records)
    return dict(
        confirmed=confirmed, unavailable=len(records) - confirmed, coverage=confirmed / len(records),
        stable_background=stable, unstable_background=unstable, stable_below_0db=stable - eligible,
        eligible=eligible, eligible_fraction=eligible / len(records),
    )


def _review_stats(records, output):
    plt = import_pyplot(show=False)
    counts = []
    for field in STRATA:
        groups = defaultdict(list)
        for row in records:
            groups[row[field]].append(row)
        for name, group in sorted(groups.items()):
            values = [r["snr_db"] for r in group if r["decision"] == "confirmed"]
            counts.append(dict(
                dimension=field, group=name, total=len(group), **_review_counts(group),
                median_snr_db=np.median(values) if values else None,
            ))
    write_csv(output / "coverage.csv", counts, counts[0].keys())
    values = [r["snr_db"] for r in records if r["decision"] == "confirmed"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.hist(values, bins="auto", color="#246f78", edgecolor="white")
    ax.axvline(0, color="#bf501c", linestyle="--")
    ax.set(xlabel="Estimated in-band SNR (dB)", ylabel="Windows",
           title=f"Reviewed SNR estimates (n={len(values)} of {len(records)})")
    fig.savefig(output / "snr_distribution.png", dpi=150)
    plt.close(fig)


def _remeasure(data, job):
    row, regions = job
    try:
        result = measure(spectrum(data.read_iq(row), data.sample_rate), reviewed=True, **regions)
    except (TypeError, ValueError) as exc:
        return None, str(exc)
    if result["status"] != "candidate":
        return None, result["reason"]
    return result, None


def finalize(data, package, review_csv, output, *, workers=1):
    meta = json.loads((package / "summary.json").read_text(encoding="utf-8"))
    legacy = "review_mode" not in meta
    rows = review_selection(data, meta["split"], meta["pilot"], legacy=legacy)
    mapping = package / "private/sample_mapping.csv"
    if (data.split_sha256 != meta["split_sha256"]
            or compute_file_sha256(mapping) != meta["mapping_sha256"]
            or read_csv_records(mapping) != [{k: str(v) for k, v in r.items()} for r in rows]):
        raise ValueError("Package and frozen split do not match")
    if legacy:
        expected_id = compute_file_sha256(package / "auto_estimates.csv")
    else:
        expected = _manual_metadata(data, meta["split"], meta["pilot"], rows, mapping)
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError("Review mode, sampling parameters or rules do not match")
        digests = [compute_file_sha256(package / "public/samples" / f"{r['blind_id']}.js") for r in rows]
        expected_id = snr_review.package_id(expected, digests)
    if expected_id != meta["package_id"]:
        raise ValueError("Review package content does not match package ID")
    review = _read_review(review_csv, meta["package_id"], rows, legacy=legacy)
    # 先对整包做几何预检，避免读完全部录波才发现导入的选区有误。
    grid = Grid(data.sample_rate, data.dataset.sample_length)
    failures = []
    jobs = []
    for row in rows:
        blind = row["blind_id"]
        answer = review[blind]
        if answer["decision"] == "confirmed":
            try:
                regions = {k: json.loads(answer[k]) for k in ("band_hz", "on_s", "off_s")}
                validate_regions(grid, **regions, reviewed=True)
                answer["regions"] = regions
                jobs.append((row, regions))
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                failures.append(f"{blind}: {exc}")
    if failures:
        raise ValueError("请重新核对以下选区：\n" + "\n".join(failures))

    with worker_pool(data, workers) as pool:
        results = iter(run_jobs(data, _remeasure, jobs, "复算审核区域", pool))
    records = []
    for row in rows:
        answer = review[row["blind_id"]]
        decision = answer["decision"]
        rec = dict(row, decision=decision, notes=answer["notes"],
                   p_on=None, p_off=None, p_signal=None, snr_db=None,
                   on_count=None, off_count=None, idle_total_ms=None, background_spread_db=None,
                   quality_flags=[], eligible=0)
        if decision == "confirmed":
            result, error = next(results)
            if error is not None:
                failures.append(f'{row["blind_id"]}: {error}')
                continue
            rec.update(answer["regions"])
            rec.update({k: result[k] for k in (
                "p_on", "p_off", "p_signal", "snr_db", "on_count", "off_count", "idle_total_ms",
                "background_spread_db", "quality_flags",
            )})
            # 单段和位置提示只供复核。本底波动超限时保留估计值，排除出正式曲线。
            rec["eligible"] = int(rec["snr_db"] >= MIN_SNR_DB and "unstable_background" not in rec["quality_flags"])
        records.append(rec)
    if failures:
        raise ValueError("请重新核对以下选区，或将无法估计的窗标为不可估：\n" + "\n".join(failures))

    manifest = output / "snr_manifest.csv"
    _save_records(manifest, records)
    _review_stats(records, output)
    counts = _review_counts(records)
    decisions = {k: counts.pop(k) for k in ("confirmed", "unavailable")}
    flag_counts = Counter(flag for r in records for flag in r["quality_flags"])
    write_json(output / "summary.json", dict(
        **meta, review_sha256=compute_file_sha256(review_csv), manifest_sha256=compute_file_sha256(manifest),
        decisions=decisions, quality_flag_counts=flag_counts, **counts,
    ))
    unstable = flag_counts["unstable_background"]
    if unstable:
        print(f"提醒：{unstable} 窗本底波动超过 {MAX_SPREAD_DB:g} dB，已保留估计值并排除出正式曲线。"
              "请在 snr_manifest.csv 中查看 unstable_background 标记。")


def reviewed_test_rows(data, manifest):
    """按物理键关联正式复算清单与测试正例，保留弱信号供自然 SNR 分箱。"""
    meta = json.loads((manifest.parent / "summary.json").read_text(encoding="utf-8"))
    if (meta["split"] != "test" or meta["pilot"] or meta["split_sha256"] != data.split_sha256
            or compute_file_sha256(manifest) != meta.get("manifest_sha256")):
        raise ValueError("Expected finalized test manifest from this split")
    rows = read_csv_records(manifest)
    expected = {sample_key(r): r for r in data.rows["test"] if r["detection_label"]}
    if len(rows) != len(expected) or {sample_key(r) for r in rows} != expected.keys():
        raise ValueError("Incomplete test manifest")
    return [(expected[sample_key(r)], r) for r in rows]


def eligible_test_samples(data, manifest):
    """受控注噪仅纳入原始 SNR 可达到全部目标档的稳定正例。"""
    selected = []
    for identity, r in reviewed_test_rows(data, manifest):
        # 仅早期 snr 清单可省略 eligible，当时复算已拒绝本底不稳的样本。
        legacy = r["decision"] == "snr" and "eligible" not in r
        if (r["decision"] in ("confirmed", "snr") and float(r["snr_db"]) >= MIN_SNR_DB
                and (legacy or r.get("eligible") == "1")):
            selected.append(dict(
                identity,
                **{k: json.loads(r[k]) for k in ("band_hz", "on_s", "off_s")},
                **{k: float(r[k]) for k in ("p_on", "p_off", "p_signal", "snr_db")},
            ))
    return sorted(selected, key=sample_key)
