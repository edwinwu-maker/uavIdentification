"""V2 图传训练集按 MAT 与物理时间片配对组批。"""

from collections import defaultdict
from collections.abc import Iterator
import random

from torch.utils.data import Subset


# 按 RF0、RF1 顺序区分正例所在通道和双路背景。
_PAIR_GROUPS = {
    ((1, None), (0, "paired_opposite")): 0,
    ((0, "paired_opposite"), (1, None)): 1,
    ((0, "background"), (0, "background")): 2,
}


def iter_pair_batches(subset: Subset, pairs_per_batch: int, seed: int, epoch: int) -> Iterator[list[int]]:
    """返回子集内局部索引。每对按 RF0、RF1 排列，同一批中每个 MAT 只出现一对。"""
    if pairs_per_batch not in (3, 9, 17):
        raise ValueError("pairs_per_batch must be 3, 9 or 17")
    if epoch < 1:
        raise ValueError("epoch must start at 1")
    batches, remainder = divmod(len(subset), 2 * pairs_per_batch)
    if not batches or remainder:
        raise ValueError("Expected a nonempty split divisible into complete pair batches")

    samples = [subset.dataset.index[i] for i in subset.indices]
    by_file = defaultdict(lambda: defaultdict(list))
    for i, sample in enumerate(samples):
        by_file[sample.source_file][sample.source_sample_idx].append(i)

    groups = [[], [], []]
    for name, slices in sorted(by_file.items()):
        if len(slices) > batches:
            raise ValueError(f"Too many pairs for distinct MAT batches: {name}")
        file_groups = set()
        pairs = []
        for idx, pair in sorted(slices.items()):
            pair.sort(key=lambda i: samples[i].rf_channel)
            group = _PAIR_GROUPS.get(tuple((samples[i].detection_label, samples[i].negative_source) for i in pair))
            if [samples[i].rf_channel for i in pair] != [0, 1] or group is None:
                raise ValueError(f"Invalid IQ pair: {name}, slice {idx}")
            file_groups.add(group)
            pairs.append(pair)
        if len(file_groups) != 1:
            raise ValueError(f"Inconsistent positive RF channel: {name}")
        groups[file_groups.pop()].append(pairs)

    if any(sum(map(len, group)) < batches for group in groups[:2]):
        raise ValueError("Each batch requires positive samples on both RF channels")

    # 三组连续轮发，跨组不重置位置。一个 MAT 的时间片连续且不超过批次数，因此不会同批重遇。
    rng = random.Random(f"{seed}:{epoch}")
    result = [[] for _ in range(batches)]
    position = 0
    for group in groups:
        rng.shuffle(group)
        for pairs in group:
            rng.shuffle(pairs)
            for pair in pairs:
                result[position % batches].append(pair)
                position += 1
    rng.shuffle(result)
    for batch in result:
        rng.shuffle(batch)
        yield [i for pair in batch for i in pair]
