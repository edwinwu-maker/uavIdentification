"""STFT 与 SCF 共用的有界 IQ 预读。进程间只传递任务信息和共享内存槽号。"""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory

import h5py
import numpy as np

from src.data.drone_rfa_io import read_selected_iq_samples
from src.preprocess.config import ScfConfig, StftConfig


def _fill_slot(path, channel, indices, sample_length, iq_reader, name, slot, slot_samples):
    memory = SharedMemory(name=name)
    try:
        offset = slot * slot_samples * sample_length * np.dtype(np.complex64).itemsize
        target = np.ndarray((len(indices), 1, sample_length), np.complex64, memory.buf, offset)
        with h5py.File(path, "r") as src:
            read_selected_iq_samples(
                src, rf_channel=channel, sample_length=sample_length, sample_indices=indices,
                iq_reader=iq_reader, out=target,
            )
    finally:
        memory.close()


@contextmanager
def reader_pool(config: StftConfig | ScfConfig):
    """跨文件复用进程池，所有子进程退出后再释放共享内存。"""
    if not config.reader_workers:
        yield None
        return

    # SCF 固定单条预读，--batch-size 仅作用于 STFT。
    slot_samples = config.batch_size if isinstance(config, StftConfig) else 1
    shape = (config.reader_workers + 1, slot_samples, 1, config.sample_length)
    memory = SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(np.complex64).itemsize)
    try:
        slots = np.ndarray(shape, np.complex64, memory.buf)
        with ProcessPoolExecutor(config.reader_workers, mp_context=get_context("spawn")) as pool:
            yield pool, memory.name, slots
    finally:
        memory.close()
        memory.unlink()


def iter_iq_batches(src, jobs, config: StftConfig | ScfConfig, readers):
    """返回 (目标行, 通道, 原始索引, IQ)。调用方须在取下一批前完成当前批的设备读取。"""
    if readers is None:
        for row, channel, indices in jobs:
            yield row, channel, indices, read_selected_iq_samples(
                src, rf_channel=channel, sample_length=config.sample_length, sample_indices=indices,
                iq_reader=config.iq_reader,
            )
        return

    pool, name, slots = readers
    slot_samples = slots.shape[1]
    free = list(range(len(slots)))
    pending = {}
    jobs = iter(jobs)
    try:
        while True:
            while free and (job := next(jobs, None)) is not None:
                _, channel, indices = job
                if len(indices) > slot_samples:
                    raise ValueError(
                        f"Prefetch job has {len(indices)} samples, exceeding slot capacity {slot_samples}"
                    )
                slot = free.pop()
                future = pool.submit(
                    _fill_slot, src.filename, channel, indices,
                    config.sample_length, config.iq_reader, name, slot, slot_samples,
                )
                pending[future] = slot, job
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # 每消费一个槽位就立即补交任务，避免多个同时完成时读进程一起空转。
            future = next(iter(done))
            future.result()
            slot, (row, channel, indices) = pending.pop(future)
            yield row, channel, indices, slots[slot, :len(indices)]
            free.append(slot)
    finally:
        # 异常或提前退出时取消未启动任务并等待在途任务完成，防止跨文件槽位写入竞争。
        for future in pending:
            future.cancel()
        if pending:
            wait(pending)
