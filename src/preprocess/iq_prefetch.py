"""STFT 专用的有界 IQ 预读。进程间只传递任务信息和共享内存槽号。"""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory

import h5py
import numpy as np

from src.data.drone_rfa_io import read_selected_iq_samples
from src.preprocess.config import StftConfig


def _fill_slot(path, channel, indices, config, name, slot):
    memory = SharedMemory(name=name)
    try:
        offset = slot * config.batch_size * config.sample_length * np.dtype(np.complex64).itemsize
        target = np.ndarray((len(indices), 1, config.sample_length), np.complex64, memory.buf, offset)
        with h5py.File(path, "r") as src:
            read_selected_iq_samples(
                src, rf_channel=channel, sample_length=config.sample_length, sample_indices=indices,
                iq_reader=config.iq_reader, out=target,
            )
    finally:
        memory.close()


@contextmanager
def reader_pool(config: StftConfig):
    """跨文件复用进程池，所有子进程退出后再释放共享内存。"""
    if not config.reader_workers:
        yield None
        return

    shape = (config.reader_workers + 1, config.batch_size, 1, config.sample_length)
    memory = SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(np.complex64).itemsize)
    try:
        slots = np.ndarray(shape, np.complex64, memory.buf)
        with ProcessPoolExecutor(config.reader_workers, mp_context=get_context("spawn")) as pool:
            yield pool, memory.name, slots
    finally:
        memory.close()
        memory.unlink()


def iter_iq_batches(src, jobs, config, readers):
    """返回 (目标行, 通道, 原始索引, IQ)。调用方须在取下一批前完成当前批的设备读取。"""
    if readers is None:
        for row, channel, indices in jobs:
            yield row, channel, indices, read_selected_iq_samples(
                src, rf_channel=channel, sample_length=config.sample_length, sample_indices=indices,
                iq_reader=config.iq_reader,
            )
        return

    pool, name, slots = readers
    free = list(range(len(slots)))
    pending = {}
    jobs = iter(jobs)
    while True:
        while free and (job := next(jobs, None)) is not None:
            slot = free.pop()
            _, channel, indices = job
            future = pool.submit(_fill_slot, src.filename, channel, indices, config, name, slot)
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
