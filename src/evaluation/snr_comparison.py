"""独立重标完成后，按物理样本配对比较两份训练试验结果。"""

import json

import numpy as np

from src.utils.files import compute_file_sha256, read_csv_records, write_csv, write_json
from .snr_dataset import sample_key
from .snr_review import VERSION


def _pilot(directory, mode):
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    path = directory / "snr_manifest.csv"
    if (meta["split"] != "train" or not meta["pilot"] or meta.get("review_mode") != mode
            or compute_file_sha256(path) != meta.get("manifest_sha256")):
        raise ValueError(f"Expected finalized training pilot: {directory}")
    rows = read_csv_records(path)
    indexed = {sample_key(r): r for r in rows}
    if len(indexed) != len(rows) or len(rows) != meta["num_samples"]:
        raise ValueError(f"Incomplete or duplicate pilot samples: {directory}")
    return meta, indexed


def _paired(old, new):
    result = {k: new[k] for k in ("source_file", "source_sample_idx", "rf_channel")}
    for prefix, row in (("v4", old), ("manual", new)):
        for field in ("blind_id", "decision", "snr_db", "eligible", "background_spread_db", "notes"):
            result[f"{prefix}_{field}"] = row[field]
        for kind in ("on", "off"):
            segments = json.loads(row[f"{kind}_s"])
            result[f"{prefix}_{kind}_count"] = len(segments)
            result[f"{prefix}_{kind}_ms"] = 1000 * sum(b-a for a, b in segments)
        result[f"{prefix}_unstable"] = ("unstable_background" in json.loads(row["quality_flags"])
                                        if row["decision"] == "confirmed" else None)
    # 不能将不可估视作本底稳定或零分贝。
    delta = unstable = None
    if old["decision"] == new["decision"] == "confirmed":
        delta = float(new["snr_db"]) - float(old["snr_db"])
        unstable = result["manual_unstable"] != result["v4_unstable"]
    return dict(result, delta_db=delta, background_changed=unstable,
                eligibility_changed=old["eligible"] != new["eligible"],
                decision_changed=old["decision"] != new["decision"],
                abs_delta_ge_1db=delta is not None and abs(delta) >= 1,
                disputed=any("归属争议" in r["notes"] for r in (old, new)))


def _summary(rows):
    errors = [abs(r["delta_db"]) for r in rows if r["delta_db"] is not None]
    totals = {f"{prefix}_{field}": sum(r[f"{prefix}_{field}"] for r in rows)
              for prefix in ("v4", "manual") for field in ("on_count", "off_count", "on_ms", "off_ms")}
    counts = {k: sum(bool(r[k]) for r in rows) for k in
              ("eligibility_changed", "decision_changed", "background_changed", "abs_delta_ge_1db", "disputed")}
    return dict(total=len(rows), both_confirmed=len(errors), **totals, **counts,
                median_abs_db=float(np.median(errors)) if errors else None,
                p90_abs_db=float(np.percentile(errors, 90)) if errors else None,
                max_abs_db=max(errors, default=None))


def compare(baseline, manual, output):
    before, old = _pilot(baseline, None)
    after, new = _pilot(manual, VERSION)
    if before["split_sha256"] != after["split_sha256"] or old.keys() != new.keys():
        raise ValueError("Pilot split or physical samples differ")
    rows = [_paired(old[k], new[k]) for k in new]
    write_csv(output / "paired.csv", rows, rows[0].keys())
    groups = {f"RF{rf}": _summary([r for r in rows if r["rf_channel"] == rf])
              for rf in sorted({r["rf_channel"] for r in rows})}
    write_json(output / "summary.json", dict(v4_sha256=before["manifest_sha256"],
                                            manual_sha256=after["manifest_sha256"],
                                            overall=_summary(rows), **groups))
