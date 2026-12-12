import random

import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    """设置 Python、NumPy 和 PyTorch 的全局随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_device(device: str | torch.device, logger) -> torch.device:
    """解析并记录计算设备；CUDA 模式下同时设置当前进程设备。"""
    resolved = torch.device(device)
    if resolved.type == "cuda":
        torch.cuda.set_device(resolved)
    logger.info("Using device: %s", resolved, stacklevel=2)
    if resolved.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(resolved), stacklevel=2)
    return resolved


def default_device(*, cuda_available: bool | None = None, mps_available: bool | None = None) -> str:
    """按 CUDA > MPS > CPU 优先级返回默认设备字符串。"""
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if mps_available is None:
        mps_available = torch.backends.mps.is_available()
    if cuda_available:
        return "cuda:0"
    return "mps" if mps_available else "cpu"


def resolve_device(device: str | torch.device) -> torch.device:
    """解析设备并检查 CUDA/MPS 后端可用性，不可用时抛出 RuntimeError。"""
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    return resolved
