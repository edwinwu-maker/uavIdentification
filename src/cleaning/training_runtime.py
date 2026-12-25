"""DeepCluster 训练的设备配置、数据传输与全量编码。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
from logging import Logger
import os
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models import StftCNN


def configure_determinism() -> None:
    # 训练入口为独立进程，在线程池初始化后也显式限制原生库。
    from threadpoolctl import threadpool_limits
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def training_clock(device: torch.device) -> float:
    """等待设备完成异步任务，确保训练计时不跨越预加载和审核阶段。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


def _resolve_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    if not use_amp or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _set_cuda_tf32(enabled: bool) -> None:
    """设置 CUDA matmul/cuDNN 卷积 TF32；优先使用 PyTorch 2.9+ 新接口避免弃用告警。"""
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = "tf32" if enabled else "ieee"
    else:
        matmul.allow_tf32 = enabled

    cudnn = torch.backends.cudnn
    cudnn_conv = getattr(cudnn, "conv", None)
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        cudnn_conv.fp32_precision = "tf32" if enabled else "ieee"
    else:
        cudnn.allow_tf32 = enabled


def make_adamw(params, *, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    """CUDA 下优先使用 fused AdamW 降低小网络逐参数内核启动开销。"""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def make_device_generator(device: torch.device, seed: int) -> torch.Generator:
    """尽量在目标设备上创建随机数生成器，减少增强时的跨设备拷贝。"""
    if device.type in ("cuda", "mps"):
        try:
            return torch.Generator(device=device).manual_seed(seed)
        except RuntimeError:
            pass
    return torch.Generator().manual_seed(seed)


def maybe_compile_model(
    model: StftCNN,
    device: torch.device,
    logger: Logger | None,
) -> nn.Module:
    """在具备 Triton 与 Volta+ 架构的 CUDA 上启用 torch.compile；否则静默回退 eager。"""
    if device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except RuntimeError:
        return model
    if major < 7:
        return model
    # Windows CUDA 往往未安装 Triton，先探测避免 Inductor 在首轮前向报错。
    if importlib.util.find_spec("triton") is None:
        if logger is not None:
            logger.info("DeepCluster torch.compile skipped: triton not available, using eager mode")
        return model
    try:
        compiled = torch.compile(model)
        if logger is not None:
            logger.info("DeepCluster enabled torch.compile (Inductor) for CUDA execution")
        return compiled
    except Exception as exc:
        if logger is not None:
            logger.warning("DeepCluster torch.compile unavailable (%s), falling back to eager mode", exc)
        return model


class _PinnedStagingQueue:
    """CUDA 双槽位 pinned buffer + 独立 copy_stream 异步预取；非 CUDA 直接传输。"""

    def __init__(self, max_batch: int, sample_shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        self._device, self._slot, self._recorded = device, 0, [False, False]
        enabled = device.type == "cuda" and max_batch > 0
        self._buffers = (
            [torch.empty((max_batch, *sample_shape), dtype=dtype, pin_memory=True) for _ in range(2)]
            if enabled else None
        )
        self._events = [torch.cuda.Event() for _ in range(2)] if enabled else None
        self._copy_stream = torch.cuda.Stream(device=device) if enabled else None

    def enqueue(
        self, source: torch.Tensor, indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """在独立 copy_stream 发起异步 H2D 拷贝，返回 (目标设备张量, 就绪事件)。"""
        if self._buffers is None or self._events is None or self._copy_stream is None:
            batch = source if indices is None else torch.index_select(source, 0, indices)
            return batch.to(self._device, non_blocking=True), None
        slot, self._slot = self._slot, self._slot ^ 1
        if self._recorded[slot]:
            # 仅等待该槽位上一次 H2D DMA 完成，不阻塞在计算流前反向之后。
            self._events[slot].synchronize()
        batch_len = source.shape[0] if indices is None else indices.shape[0]
        buf = self._buffers[slot][:batch_len]
        if indices is None:
            buf.copy_(source)
        else:
            torch.index_select(source, 0, indices, out=buf)
        with torch.cuda.stream(self._copy_stream):
            tensor = buf.to(self._device, non_blocking=True)
            self._events[slot].record(self._copy_stream)
        self._recorded[slot] = True
        return tensor, self._events[slot]

    def consume(self, tensor: torch.Tensor, event: torch.cuda.Event | None) -> torch.Tensor:
        """在当前计算流上建立对 copy_stream 拷贝完成的 GPU 侧依赖并登记跨流生命周期。"""
        if event is not None and self._device.type == "cuda":
            compute_stream = torch.cuda.current_stream(self._device)
            compute_stream.wait_event(event)
            tensor.record_stream(compute_stream)
        return tensor


@torch.inference_mode()
def _precompute_modulation_spectra(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_channels_last: bool,
) -> torch.Tensor:
    """无噪声扰动时调制谱对时间循环平移严格不变，全量 FP32 预计算一次复用。"""
    sample_count = stft_tensors.shape[0]
    chunk_size = max(batch_size, 128)
    first_batch = stft_tensors[: min(chunk_size, sample_count)].to(device=device, dtype=torch.float32)
    first_spec = model.modulation._modulation_spectrum(first_batch)
    spec_shape = (sample_count, *first_spec.shape[1:])
    spec_nbytes = int(np.prod(spec_shape)) * first_spec.element_size()

    # CUDA 空闲显存充足时直接常驻 GPU（7815 样本仅 ~488 MiB），否则留在 CPU。
    target_device = device
    if device.type == "cuda":
        free_vram, _ = torch.cuda.mem_get_info(device)
        if free_vram < spec_nbytes + 4 * 1024**3:
            target_device = torch.device("cpu")

    spectra = torch.empty(spec_shape, dtype=first_spec.dtype, device=target_device)
    if use_channels_last and target_device.type == "cuda":
        spectra = spectra.to(memory_format=torch.channels_last)
    spectra[: first_spec.shape[0]].copy_(first_spec, non_blocking=(target_device.type == "cuda"))

    for start in range(first_spec.shape[0], sample_count, chunk_size):
        end = min(start + chunk_size, sample_count)
        batch = stft_tensors[start:end].to(device=device, dtype=torch.float32)
        spec = model.modulation._modulation_spectrum(batch)
        spectra[start:end].copy_(spec, non_blocking=(target_device.type == "cuda"))
    return spectra


def _try_pin_dataset_to_cuda(
    stft_tensors: torch.Tensor,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    has_precomputed_mod: bool,
    max_batch: int,
    logger: Logger | None,
) -> torch.Tensor:
    """显存充裕时将数据集常驻 CUDA VRAM，彻底消除每轮 CPU 随机 gather 与 PCIe 传输。"""
    if device.type != "cuda" or stft_tensors.device.type == "cuda":
        return stft_tensors
    # 调制谱已以 FP32 预计算且启用 bf16 AMP 时，主干输入可直接以 bf16 常驻显存（显存减半、数值等价）。
    resident_dtype = (
        torch.bfloat16
        if amp_dtype == torch.bfloat16 and has_precomputed_mod
        else stft_tensors.dtype
    )
    needed_bytes = stft_tensors.numel() * torch.empty((), dtype=resident_dtype).element_size()
    # 按批大小与精度预留激活、梯度、优化器及 cuDNN/Inductor 工作区显存。
    per_sample_act = 64 * 1024 * 1024 if amp_dtype == torch.bfloat16 else 128 * 1024 * 1024
    reserve_bytes = max(4 * 1024**3, max_batch * per_sample_act + 1536 * 1024**2)
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    if free_vram < needed_bytes + reserve_bytes:
        if logger is not None:
            logger.info(
                "DeepCluster streaming STFT via async pinned copy_stream (need %.2f GiB + %.2f GiB reserve, free %.2f / %.2f GiB)",
                needed_bytes / 1024**3, reserve_bytes / 1024**3, free_vram / 1024**3, total_vram / 1024**3,
            )
        return stft_tensors

    gpu_stft = torch.empty(stft_tensors.shape, dtype=resident_dtype, device=device)
    for start in range(0, stft_tensors.shape[0], 256):
        end = min(start + 256, stft_tensors.shape[0])
        gpu_stft[start:end].copy_(stft_tensors[start:end], non_blocking=True)
    torch.cuda.synchronize(device)
    if logger is not None:
        logger.info(
            "DeepCluster pinned full STFT dataset to %s (%s, %.2f GiB)",
            device, resident_dtype, needed_bytes / 1024**3,
        )
    return gpu_stft


@dataclass
class TrainingRuntime:
    """跨轮次复用已准备好的 STFT、调制谱和传输队列。"""

    device: torch.device
    stft_tensors: torch.Tensor
    amp_dtype: torch.dtype | None
    use_channels_last: bool
    mod_spectra: torch.Tensor | None
    staging: _PinnedStagingQueue | None

    def batches(
        self,
        batch_size: int,
        *,
        desc: str,
        sampled_indices: torch.Tensor | None = None,
        sampled_indices_gpu: torch.Tensor | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """编码按原序切片，训练按有放回采样顺序取批，返回批次在该序列中的起止位置。"""
        source = self.stft_tensors
        sample_count = source.shape[0]
        starts = range(0, sample_count, batch_size)
        staging = self.staging
        if staging is None:
            for start in tqdm(starts, desc=desc, leave=False):
                end = min(start + batch_size, sample_count)
                if sampled_indices is None:
                    yield start, end, source[start:end]
                else:
                    assert sampled_indices_gpu is not None
                    yield start, end, source.index_select(0, sampled_indices_gpu[start:end])
            return

        def enqueue(start: int) -> tuple[torch.Tensor, torch.cuda.Event | None]:
            end = min(start + batch_size, sample_count)
            if sampled_indices is None:
                return staging.enqueue(source[start:end])
            return staging.enqueue(source, sampled_indices[start:end])

        # 先提交下一批，再在计算流上等待当前批，保留双槽位的传输与计算重叠。
        prefetched = enqueue(0) if starts else None
        for start in tqdm(starts, desc=desc, leave=False):
            end = min(start + batch_size, sample_count)
            assert prefetched is not None
            current = prefetched
            prefetched = enqueue(end) if end < sample_count else None
            yield start, end, staging.consume(*current)

    def modulation_batch(
        self,
        start: int,
        end: int,
        sampled_indices: torch.Tensor | None = None,
        sampled_indices_gpu: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """按 STFT 批次相同的顺序取预计算谱，在谱所在设备上完成索引。"""
        spectra = self.mod_spectra
        if spectra is None:
            return None
        if sampled_indices is None:
            batch = spectra[start:end]
        else:
            indices = sampled_indices_gpu if spectra.device == self.device else sampled_indices
            assert indices is not None
            batch = spectra.index_select(0, indices[start:end])
        if batch.device != self.device:
            batch = batch.to(device=self.device, non_blocking=True)
        if self.use_channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        return batch


def prepare_runtime(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    encode_batch_size: int,
    cluster_sampling: str,
    augment_noise_std: float,
    deterministic: bool,
    logger: Logger | None,
) -> TrainingRuntime:
    """按设备和增强配置准备模型布局、调制谱及 STFT 传输路径。"""
    sample_count = stft_tensors.shape[0]

    amp_dtype = _resolve_amp_dtype(device, use_amp)
    if logger is not None:
        logger.info(
            "DeepCluster batch_size=%d, encode_batch_size=%d, amp_dtype=%s, cluster_sampling=%s",
            batch_size, encode_batch_size, amp_dtype, cluster_sampling,
        )
    # 实测 cuDNN 在单通道轻量 CNN 上仅 bfloat16 受益于 channels_last；fp32/fp16 会退化。
    use_channels_last = device.type == "cuda" and amp_dtype == torch.bfloat16
    if device.type == "cuda":
        _set_cuda_tf32(not deterministic)
        torch.backends.cudnn.benchmark = not deterministic
    if use_channels_last:
        model.to(device=device, memory_format=torch.channels_last)
    else:
        model.to(device)

    max_batch = min(max(batch_size, encode_batch_size), sample_count)
    # 时间循环平移不影响调制谱，加噪时则必须重新计算。
    mod_spectra: torch.Tensor | None = None
    if augment_noise_std == 0.0 and hasattr(model, "modulation"):
        mod_spectra = _precompute_modulation_spectra(
            model, stft_tensors, batch_size=encode_batch_size, device=device, use_channels_last=use_channels_last,
        )
        if logger is not None:
            logger.info(
                "DeepCluster precomputed FP32 modulation spectra on %s (%.1f MiB)",
                mod_spectra.device, mod_spectra.nbytes / (1024 * 1024),
            )

    train_stft = _try_pin_dataset_to_cuda(
        stft_tensors, device=device, amp_dtype=amp_dtype,
        has_precomputed_mod=mod_spectra is not None, max_batch=max_batch, logger=logger,
    )
    # 仅在流式传输路径创建一次锁页双缓冲并跨全部轮次复用，避免重复 cudaHostAlloc。
    staging = (
        _PinnedStagingQueue(max_batch, train_stft.shape[1:], train_stft.dtype, device)
        if train_stft.device != device
        else None
    )
    return TrainingRuntime(device, train_stft, amp_dtype, use_channels_last, mod_spectra, staging)


@torch.inference_mode()
def extract_embeddings(
    model: nn.Module,
    runtime: TrainingRuntime,
    *,
    batch_size: int,
    latent_dim: int,
) -> np.ndarray:
    """提取全量 CNN 特征并按全局顺序返回，调用后保持 eval 模式。"""
    model.eval()
    sample_count = runtime.stft_tensors.shape[0]
    device, amp_dtype = runtime.device, runtime.amp_dtype
    embeddings = torch.empty((sample_count, latent_dim), device=device, dtype=torch.float32)
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    for start, end, inputs in runtime.batches(batch_size, desc="Encoding STFT"):
        if runtime.use_channels_last:
            inputs = inputs.to(memory_format=torch.channels_last)

        mod_batch = runtime.modulation_batch(start, end)
        with autocast_ctx:
            embeddings[start:end] = (
                model(inputs) if mod_batch is None else model(inputs, mod_spectrum=mod_batch)
            ).to(dtype=torch.float32)
    return embeddings.cpu().numpy()
