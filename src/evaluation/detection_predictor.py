"""由图传检测检查点恢复单通道、整窗 IQ 评分函数。"""

import math
from pathlib import Path

import torch

from src.models.detector import ResNet18Detector
from src.preprocess.detection_features import STFT_CONFIG, detection_stft
from src.utils.device import default_device, resolve_device
from src.utils.files import compute_file_sha256


def load_detector(checkpoint, device, data):
    """返回逐窗 logit 评分函数和检查点元数据，训练结束也可用于重载自检。"""
    path = Path(checkpoint).expanduser()
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "format_version": 1, "model": "resnet18", "preprocessing": STFT_CONFIG,
        "sample_rate": data.sample_rate, "sample_length": data.dataset.sample_length,
        "split_sha256": data.split_sha256, "alpha": 0.05,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"{path}: incompatible {key}, expected {value}")
    if not isinstance(state.get("smoke_test"), bool):
        raise ValueError(f"{path}: missing or invalid smoke_test")
    threshold = state.get("threshold")
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError(f"{path}: missing or non-finite threshold")

    resolved = resolve_device(device if device is not None else default_device())
    model = ResNet18Detector()
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(resolved).eval().requires_grad_(False)
    length = data.dataset.sample_length

    @torch.inference_mode()
    def predict_score(iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim != 3 or iq.shape[1:] != (2, length) or iq.dtype != torch.float32:
            raise ValueError(f"Expected float32 IQ with shape [B, 2, {length}]")
        # 保留原始 logit，避免 sigmoid 饱和后相邻分数在冻结阈值处并列。
        logits, _ = model(detection_stft(iq.to(resolved)))
        return logits.float().cpu()

    metadata = {k: state[k] for k in (*expected, "threshold", "smoke_test", "method", "seed", "epoch")}
    metadata.update(checkpoint_sha256=compute_file_sha256(path), device=str(resolved))
    return predict_score, metadata
