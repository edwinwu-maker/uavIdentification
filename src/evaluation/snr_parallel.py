"""窗级任务调度。进程间只传索引、选区和小型结果，IQ 在本进程内读取。"""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from multiprocessing import get_context
from multiprocessing.util import Finalize
import signal
import threading

import torch
from tqdm import tqdm


def _init_worker(data, threads):
    global _data
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # 保持 energy 的浮点归约顺序。H5 缓存反序列化后为空，由各进程按需打开。
    torch.set_num_threads(threads)
    _data = data
    Finalize(None, data.dataset.close, exitpriority=10)


def _execute(fn, job):
    return fn(_data, job)


@contextmanager
def worker_pool(data, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield None
        return
    executor = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker,
                                   initargs=(data, torch.get_num_threads()))
    try:
        yield executor, 2 * workers
    finally:
        # 等待正在写样本 JS 的任务退出后，外层才能清理临时目录。
        executor.shutdown(wait=True, cancel_futures=True)


def _submit(executor, fn, job):
    # spawn 初次提交会向子进程传输索引。避免 Ctrl+C 截断传输并留下未登记的进程。
    if (threading.current_thread() is not threading.main_thread()
            or signal.getsignal(signal.SIGINT) != signal.default_int_handler):
        return executor.submit(_execute, fn, job)
    interrupted = False

    def defer_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    with ExitStack() as restore:
        previous = signal.signal(signal.SIGINT, defer_interrupt)
        restore.callback(signal.signal, signal.SIGINT, previous)
        if hasattr(signal, "pthread_sigmask"):
            # 终端向整个前台进程组发送 SIGINT。子进程启动期间继承屏蔽，之后由主进程统一处理。
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            restore.callback(signal.pthread_sigmask, signal.SIG_SETMASK, mask)
        future = executor.submit(_execute, fn, job)
    if interrupted:
        raise KeyboardInterrupt
    return future


def run_jobs(data, fn, jobs, desc, pool=None):
    """最多预提交两轮任务，按原顺序返回，避免慢窗阻塞后续任务的提交。"""
    if pool is None:
        return [fn(data, job) for job in tqdm(jobs, desc=desc)]
    executor, limit = pool
    results = [None] * len(jobs)
    pending = {}
    with tqdm(total=len(jobs), desc=desc) as progress:
        index = 0
        while index < len(jobs) or pending:
            while index < len(jobs) and len(pending) < limit:
                future = _submit(executor, fn, jobs[index])
                pending[future] = index
                index += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                results[pending.pop(future)] = future.result()
                progress.update()
    return results
