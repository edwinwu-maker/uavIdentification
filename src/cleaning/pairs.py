"""跨通道择优。保留聚类审核结论，另记最终训练处置。"""

from pathlib import Path

from src.cleaning.manifest import parse_review_boolean
from src.data.h5_schema import read_feature_pair
from src.utils.files import H5FileHandleCache, read_csv_records, write_csv
from src.utils.plot import StftReviewPlotter


def _conflicts(rows):
    pairs = {}
    for row in rows:
        if row["original_label"] == 0:
            continue
        key = row["source_file"], row["source_sample_idx"]
        pair = pairs.setdefault(key, {})
        channel = row["rf_channel"]
        if channel in pair:
            raise ValueError(f"Duplicate RF{channel} for {key}")
        pair[channel] = row

    conflicts = {}
    for key, pair in pairs.items():
        if set(pair) != {0, 1}:
            raise ValueError(f"Missing RF partner for {key}")
        if all(row["candidate_decision"] == "keep" for row in pair.values()):
            conflicts[key] = pair

    return conflicts


def select_pairs(rows, review_csv=None):
    for row in rows:
        row["candidate_decision"] = row["decision"]
        row["candidate_reason"] = row["decision_reason"]
    conflicts = _conflicts(rows)
    choices = {}
    if review_csv is not None:
        for item in read_csv_records(review_csv):
            key = item["source_file"], int(item["source_sample_idx"])
            if key in choices or key not in conflicts:
                raise ValueError(f"Duplicate or unknown pair review: {key}")
            choice = item["selected_rf"].strip()
            if choice not in ("", "0", "1") or int(item["sample_length"]) != conflicts[key][0]["sample_length"]:
                raise ValueError(f"Invalid pair review: {key}")
            confirmed = parse_review_boolean(item["confirmed"], "confirmed")
            choices[key] = int(choice) if confirmed and choice else None

    for key, pair in conflicts.items():
        choice = choices.get(key)
        for ch, row in pair.items():
            if choice is None:
                row.update(decision="quarantine", decision_reason="pending_pair_review")
            else:
                row.update(decision="keep" if ch == choice else "not_selected", decision_reason="manual_pair_choice")
    return conflicts


def write_pair_reviews(root: Path, output: Path, rows):
    return write_pair_conflicts(root, output, _conflicts(rows))


def write_pair_conflicts(root: Path, output: Path, conflicts):
    """复用择优时已校验的冲突分组，保留原始时间片顺序。"""
    fields = ("source_file", "source_sample_idx", "sample_length", "image_path", "selected_rf", "confirmed")
    reviews = []
    with H5FileHandleCache() as cache, StftReviewPlotter(dual=True) as plotter:
        for i, ((filename, idx), pair) in enumerate(conflicts.items(), 1):
            name = f"P{i:06d}"
            image = f"pair_images/{name}.png"
            data = cache.get(str(root / filename))["stft"]
            maps = read_feature_pair(data, pair[0]["source_row_idx"], pair[1]["source_row_idx"])
            plotter.save(maps, output / image, title=name)
            chosen = next((ch for ch in pair if pair[ch]["decision"] == "keep"), "")
            reviews.append(dict(zip(fields, (filename, idx, pair[0]["sample_length"], image, chosen, chosen != ""))))
    write_csv(output / "pair_review.csv", reviews, fields)
    return {"pair_count": len(reviews), "pending_pairs": sum(not r["confirmed"] for r in reviews)}
