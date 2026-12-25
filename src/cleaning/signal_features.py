"""冻结 D2_D3 v1，沿一次真实前向提取阶段二的分层特征。"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models import StftCNN


def load_model(
    path: str | Path,
    device: str | torch.device,
    *,
    expected_rf_channel: int | None = 0,
) -> StftCNN:
    """核对单通道 D2_D3 v1 输入约定并恢复权重不能表达的池化与调制参数。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "model_variant": "d2_d3_v1", "input_mode": "stft", "in_channels": 1,
        "input_size": list(StftCNN.input_size), "stem_type": "asymmetric",
        "pool_type": "subband_mil", "feature_transform": "l2",
        "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"{path}: incompatible {key}, expected {value}")
    parameters = checkpoint["parameters"]
    rf_channels = parameters.get("rf_channels")
    if expected_rf_channel is None:
        if rf_channels not in ([0], [1]):
            raise ValueError(f"{path}: expected single-channel rf_channels ([0] or [1]), got {rf_channels!r}")
    elif rf_channels != [expected_rf_channel]:
        raise ValueError(f"{path}: expected rf_channels={[expected_rf_channel]}, got {rf_channels!r}")
    keys = ("mod_tau", "stft_time_topk", "periodicity_alpha", "periodicity_target", "mod_embedding_beta")
    for key in keys:
        if key not in checkpoint or checkpoint[key] != parameters.get(key):
            raise ValueError(f"{path}: missing or inconsistent {key}")
    use_modulation = checkpoint.get("use_modulation")
    if not isinstance(use_modulation, bool) or parameters.get("use_modulation", True) != use_modulation:
        raise ValueError(f"{path}: missing or inconsistent use_modulation")
    model = StftCNN(use_modulation=use_modulation, **{key: checkpoint[key] for key in keys})
    for key in ("latent_dim", "fused_embedding_dim", "mod_embedding_dim"):
        if checkpoint.get(key) != getattr(model, key):
            raise ValueError(f"{path}: incompatible {key}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def extract_features(
    model: StftCNN, inputs: torch.Tensor, *, raw_bands: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """F1–F4 使用逐通道最大值和均值，F5–F6 保留原值，F7 对齐聚类的 L2 输入。"""
    model.eval()
    layers = {
        "F1": model.encoder_conv, "F2": model.subbands,
        "F4": model.mil_head.fusion, "F5": model.mil_head, "F6": model.encoder_fc,
    }
    if model.use_modulation:
        layers["F3"] = model.modulation.subbands
    captured = {}

    def capture(name):
        def hook(module, args, output):
            captured[name] = output
            # AL 在调制子带投影之后增强，融合层输入的后半段即增强结果。
            if name == "F4" and model.periodicity_alpha > 0 and model.periodicity_target == "modulation":
                captured["F3_gain"] = args[0].chunk(2, dim=1)[1]
        return hook

    with ExitStack() as stack:
        for name, module in layers.items():
            stack.callback(module.register_forward_hook(capture(name)).remove)
        embedding = model(inputs)

    result = {}
    for name in ("F1", "F2", "F3", "F3_gain", "F4"):
        if name in ("F3", "F3_gain") and name not in captured:
            continue
        features = captured[name].flatten(2)
        if raw_bands is not None and name != "F1":
            raw_bands[name] = features
        result[name] = torch.cat((features.amax(dim=-1), features.mean(dim=-1)), dim=1)
    result["F5"] = captured["F5"]
    result["F6"] = captured["F6"]
    result["F7"] = F.normalize(embedding.float(), dim=1, eps=1e-12)
    return result
