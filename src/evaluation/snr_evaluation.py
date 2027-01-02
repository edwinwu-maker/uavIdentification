"""独立的窗级检测评估，所有模型共用验证集工作点和可复现的 IQ 扰动。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
from importlib import import_module
import json
import math

import torch

from src.utils.files import compute_file_sha256, write_csv, write_json
from .detection_metrics import SOURCES, binary_metrics, calibrate_threshold, detected, plot_curves
from .snr_dataset import STRATA, eligible_test_samples, reviewed_test_rows, sample_key
from .snr_estimation import MAX_SPREAD_DB
from .snr_matching import match_negatives, pairing_metadata, reuse_pairs, write_pairs
from .snr_noise import MAX_POWER_ERROR_DB, MIN_SNR_DB, RATIOS, TARGETS, group_sweep
from .snr_parallel import run_jobs, worker_pool

REPEATS = 3
ALPHA = 0.05


def energy_score(iq_batch: torch.Tensor) -> torch.Tensor:
    """输入为 CPU 上 [B,2,N] 的 float32 IQ，每窗返回一个分数，越大越可能有图传。"""
    return iq_batch.square().sum(dim=(1, 2)) / iq_batch.shape[-1]


def _load_predictor(name):
    if name == "energy":
        return energy_score
    module, sep, function = name.partition(":")
    if not sep or not module or not function:
        raise ValueError("Expected energy or module:predict_score")
    return getattr(import_module(module), function)


@torch.inference_mode()
def _score(predict, iq):
    q = predict(torch.from_numpy(iq).unsqueeze(0))
    if (not isinstance(q, torch.Tensor) or q.shape != (1,)
            or not q.is_floating_point() or not torch.isfinite(q).all()):
        raise ValueError("predict_score must return one finite floating-point score per window, shape [B]")
    return float(q.item())


def _noise_seed(seed, experiment, anchor, repeat):
    # SNR 配对的两路共用正例键，跨强度复用同一标准噪声，与 CSV 行号、模型无关。
    key = [seed, experiment, anchor["split"], *sample_key(anchor), repeat]
    return int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8], "big")


def _predict_group(data, job):
    anchor, rows, predict, experiment, seed = job
    levels = {"original": (), "ratio": RATIOS, "snr": TARGETS}[experiment]
    iqs = [data.read_iq(row) for row in rows]
    identities = [{k: row[k] for k in (
        "source_file", "source_sample_idx", "rf_channel", "split", "model_code", "distance",
        "detection_label", "negative_source",
    )} for row in rows]
    scores = [[dict(identity, condition="original", db=None, repeat=0, noise_seed=None,
                    power_error_db=None, score=_score(predict, iq))]
              for identity, iq in zip(identities, iqs)]
    if levels:
        seeds = [_noise_seed(seed, experiment, anchor, i) for i in range(1, REPEATS + 1)]
        record = anchor if experiment == "snr" else None
        sweep = group_sweep(iqs, levels, seeds, record=record, sample_rate=data.sample_rate)
        for index, repeat, key, db, noisy, err in sweep:
            if err is not None and abs(err) > MAX_POWER_ERROR_DB:
                raise ValueError(f"Noise power check failed: {sample_key(rows[index])}, {err} dB")
            scores[index].append(dict(identities[index], condition=experiment, db=db, repeat=repeat,
                                      noise_seed=key, power_error_db=err, score=_score(predict, noisy)))
            del noisy
    return scores


def _predict_windows(data, windows, predict, experiment, seed, *, builtin=False, pool=None):
    # 自定义模型维持逐窗调用顺序，不能在两个窗之间交错推理。
    groups = defaultdict(list)
    for i, (row, anchor) in enumerate(windows):
        key = sample_key(anchor) if builtin and experiment == "snr" else i
        groups[key].append(i)
    jobs = [(windows[indices[0]][1], [windows[i][0] for i in indices], predict, experiment, seed)
            for indices in groups.values()]
    results = run_jobs(data, _predict_group, jobs, "逐组推理", pool if builtin else None)
    ordered = [None] * len(windows)
    for indices, scores in zip(groups.values(), results):
        for i, records in zip(indices, scores):
            ordered[i] = records
    return [r for records in ordered for r in records]


def _metrics(subset, threshold):
    result = binary_metrics([r["detection_label"] for r in subset], [r["score"] for r in subset], threshold)
    result["miss_rate"] = 1 - result["pd"] if result["pd"] is not None else None
    return result


def _trial_tables(records, threshold, model, pairs):
    # 每次噪声重复独立判决、计算指标。正例只推理一次，按其真实配对关系进入各来源的表。
    paired_keys = defaultdict(set)
    for pair in pairs:
        paired_keys[pair["negative"]["negative_source"]].add(sample_key(pair["positive"]))
    batches = defaultdict(list)
    for r in records:
        batches[r["condition"], r["db"], r["repeat"]].append(r)
    use_matches = any(condition == "snr" for condition, _, _ in batches)
    trials, strata, files = [], [], []
    for (condition, db, repeat), batch in batches.items():
        positives = [r for r in batch if r["detection_label"]]
        fields = dict(model=model, condition=condition, db=db, repeat=repeat)
        subsets = {"positive": positives} if use_matches else {"all": batch}
        for source in SOURCES:
            if use_matches:
                chosen = [r for r in positives if sample_key(r) in paired_keys[source]]
            else:
                chosen = positives
            subsets[source] = chosen + [r for r in batch if r["negative_source"] == source]
        for source, subset in subsets.items():
            trials.append(dict(
                fields, source=source, n_mat=len({r["source_file"] for r in subset}),
                **_metrics(subset, threshold),
            ))
        groups = {field: defaultdict(list) for field in STRATA}
        background = defaultdict(list)
        for row in batch:
            hit = detected(row["score"], threshold)
            if row["detection_label"]:
                for field in STRATA:
                    groups[field][row[field]].append(hit)
            elif row["negative_source"] == "background":
                background[row["source_file"]].append(hit)
        for field, by_value in groups.items():
            for key, hits in by_value.items():
                tp = sum(hits)
                strata.append(dict(fields, dimension=field, group=key, n=len(hits), tp=tp, pd=tp / len(hits)))
        for key, hits in background.items():
            fp = sum(hits)
            files.append(dict(fields, source_file=key, n=len(hits), fp=fp, pfa=fp / len(hits)))

    return trials, strata, files


def _summarize(trials, model):
    groups = defaultdict(list)
    for trial in trials:
        groups[trial["condition"], trial["db"], trial["source"]].append(trial)
    summary = []
    for (condition, db, source), group in groups.items():
        t = group[0]
        row = dict(model=model, condition=condition, db=db, source=source, repeats=len(group),
                   n_mat=t["n_mat"], n_pos=t["tp"] + t["fn"], n_neg=t["tn"] + t["fp"])
        for metric in ("accuracy", "balanced_accuracy", "miss_rate", "precision", "f1", "roc_auc"):
            values = [g[metric] for g in group]
            row[metric] = None if None in values else sum(values) / len(values)
        # 每次重复的分母相同，用总计数避免恰好 5% 的浮点均值被误判为超限。
        for metric, count, n in (("pd", "tp", row["n_pos"]), ("pfa", "fp", row["n_neg"])):
            row[metric] = sum(g[count] for g in group) / (n * len(group)) if n else None
        row["pfa_over_limit"] = row["pfa"] > ALPHA if row["pfa"] is not None else None
        summary.append(row)
    return summary


def _tables(records, threshold, model, pairs, output):
    trials, strata, files = _trial_tables(records, threshold, model, pairs)
    summary = _summarize(trials, model)
    write_csv(output / "trials.csv", trials, trials[0].keys())
    write_csv(output / "recall_by_group.csv", strata, strata[0].keys())
    write_csv(output / "background_files.csv", files,
              ("model", "condition", "db", "repeat", "source_file", "n", "fp", "pfa"))
    write_csv(output / "metrics.csv", summary, summary[0].keys())
    plot_curves(summary, output)
    return summary


def _minimum_snr(summary):
    """由高至低连续达标。最低一档也通过时只说明下界之外尚未测量。"""
    result = {}
    for source in SOURCES:
        rows = [r for r in summary if r["condition"] == "snr" and r["source"] == source]
        value = None
        for row in sorted(rows, key=lambda x: -x["db"]):
            if not row["n_neg"] or row["pd"] < .9 or row["pfa_over_limit"]:
                break
            value = row["db"]
        status = "unmatched" if not rows or not rows[0]["n_neg"] else "not_reached"
        if value is not None:
            status = "at_or_below_grid" if value == min(TARGETS) else "reached"
        result[source] = dict(status=status, db=value)
    return result


def _snr_windows(data, manifest, eligible, reuse_pairs_from, output, report, pool):
    negatives = [r for r in data.rows["test"] if not r["detection_label"]]
    metadata = pairing_metadata(data, manifest, negatives)
    if reuse_pairs_from is None:
        pairs = match_negatives(eligible, negatives, data, pool=pool)
    else:
        pairs = reuse_pairs(reuse_pairs_from, metadata, eligible, negatives)
    counts = Counter(p["negative"]["negative_source"] for p in pairs)
    report.update(**metadata, pairs_sha256=write_pairs(output, pairs), pairs_reused=reuse_pairs_from is not None,
                  eligible=len(eligible), test_positives=len(data.rows["test"]) - len(negatives),
                  matched={s: counts[s] for s in SOURCES},
                  matching_fraction={s: counts[s] / len(eligible) for s in SOURCES})
    windows = [(p, p) for p in eligible] + [(p["negative"], p["positive"]) for p in pairs]
    return windows, pairs


def _natural_bins(reviewed, records, threshold, output):
    """只对原始正例按实测 SNR 分箱，负例的虚警率仍由原有分来源表统计。"""
    originals = {sample_key(r): r for r in records if r["condition"] == "original" and r["detection_label"]}
    samples = []
    for identity, review in reviewed:
        # eligible 是受控注噪的准入标记，不能据此丢弃自然负 SNR 的窗。
        if review["decision"] not in ("confirmed", "snr"):
            continue
        if "unstable_background" in json.loads(review.get("quality_flags") or "[]"):
            continue
        db = float(review["snr_db"])
        if not math.isfinite(db):
            raise ValueError(f"Non-finite reviewed SNR: {sample_key(identity)}")
        samples.append((db, originals[sample_key(identity)]))

    def stats(low, high):
        group = [r for db, r in samples if low <= db < high]
        n = len(group)
        tp = sum(detected(r["score"], threshold) for r in group)
        rf0 = sum(r["rf_channel"] == 0 for r in group)
        return dict(n=n, n_mat=len({r["source_file"] for r in group}), rf0=rf0, rf1=n - rf0,
                    tp=tp, pd=tp / n if n else None)

    edges = (-math.inf, -5, 0, 5, 10, 15, 20, math.inf)
    bins = [dict(low_inclusive_db=lo, high_exclusive_db=hi, **stats(lo, hi)) for lo, hi in zip(edges, edges[1:])]
    write_csv(output / "natural_bins.csv", bins, bins[0].keys())
    return dict(test_positives=len(reviewed), stable=len(samples), below_0db=stats(-math.inf, 0))


def _validation_scores(data, predict, seed, report, *, builtin=False, pool=None):
    val = [(r, r) for r in data.rows["val"] if not r["detection_label"]]
    scores = _predict_windows(data, val, predict, "original", seed, builtin=builtin, pool=pool)
    grouped = {s: [r["score"] for r in scores if r["negative_source"] == s] for s in SOURCES}
    threshold = calibrate_threshold(grouped[SOURCES[0]], grouped[SOURCES[1]], ALPHA)
    if "checkpoint" in report:
        # 允许设备间的轻微舍入差异，验证和测试始终用保存的阈值判决。
        frozen = report["checkpoint"]["threshold"]
        if not math.isclose(threshold, frozen, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"Checkpoint threshold mismatch: saved {frozen}, validation {threshold}")
        report["validation_threshold"] = threshold
        threshold = frozen
    report.update(threshold=threshold, validation={
        s: dict(fp=sum(detected(q, threshold) for q in qs), n=len(qs)) for s, qs in grouped.items()
    })
    if any(v["fp"] / v["n"] > ALPHA for v in report["validation"].values()):
        raise ValueError("Frozen threshold exceeds validation false alarm budget")
    return scores, threshold


def evaluate(data, experiment, predictor, output, *, seed=42, manifest=None, workers=1, reuse_pairs_from=None,
             checkpoint=None, device=None):
    if reuse_pairs_from is not None and experiment != "snr":
        raise ValueError("--reuse-pairs-from requires --experiment snr")
    if device is not None and checkpoint is None:
        raise ValueError("--device requires --checkpoint")
    if checkpoint is not None and predictor is not None:
        raise ValueError("--checkpoint and --predictor are mutually exclusive")
    report = dict(model=predictor, experiment=experiment, seed=seed, split_sha256=data.split_sha256,
                  alpha=ALPHA, decision="score > threshold")
    reviewed = None
    if experiment == "snr":
        eligible = eligible_test_samples(data, manifest)
        if not eligible:
            raise ValueError(f"No reviewed test positives with original SNR >= {MIN_SNR_DB} dB "
                             f"and background spread <= {MAX_SPREAD_DB:g} dB")
    elif manifest is not None:
        reviewed = reviewed_test_rows(data, manifest)
        report["manifest_sha256"] = compute_file_sha256(manifest)
    builtin = predictor == "energy"
    if checkpoint is not None:
        from .detection_predictor import load_detector

        # 配对也会读取测试 IQ，先在主进程拒绝冒烟权重并复核原始验证集工作点。
        predict, metadata = load_detector(checkpoint, device, data)
        if metadata["smoke_test"]:
            raise ValueError("Cannot evaluate a smoke_test checkpoint on the test split")
        report.update(model=metadata["method"], checkpoint=metadata)
        scores, threshold = _validation_scores(data, predict, seed, report)
    with ExitStack() as stack:
        pool = stack.enter_context(worker_pool(data, workers))
        if experiment == "snr":
            windows, pairs = _snr_windows(data, manifest, eligible, reuse_pairs_from, output, report, pool)
        else:
            windows, pairs = [(r, r) for r in data.rows["test"]], []
        # 自定义模型始终在主进程按原顺序评分。
        if not builtin:
            stack.close()
            pool = None
        if checkpoint is None:
            predict = _load_predictor(predictor)
            scores, threshold = _validation_scores(data, predict, seed, report, builtin=builtin, pool=pool)
        records = _predict_windows(data, windows, predict, experiment, seed, builtin=builtin, pool=pool)
    write_csv(output / "scores.csv", scores + records, records[0].keys())
    summary = _tables(records, threshold, report["model"], pairs, output)
    if reviewed is not None:
        report["natural_snr"] = _natural_bins(reviewed, records, threshold, output)
    if experiment == "snr":
        report["minimum_snr_90"] = _minimum_snr(summary)
    write_json(output / "summary.json", report)
