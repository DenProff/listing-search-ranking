import numpy as np


def dcg10(target, score, sizes):
    """Строки сгруппированы по search_id и внутри группы отсортированы по item_id"""
    sizes = np.asarray(sizes, dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)
    position = np.arange(len(target)) - starts[group] + 1
    discount = np.where(position <= 10, 1 / np.log2(position + 1), 0)
    # При равных прогнозах стабильная сортировка сохраняет порядок по item_id
    order = np.lexsort((-np.asarray(score, dtype=float), group))
    # Каждый индекс в starts отмечает начало новой суммы DCG
    return np.add.reduceat(np.asarray(target)[order] * discount, starts)


def ndcg10(target, score, sizes):
    # Сортировка по самим меткам даёт максимально возможный DCG для каждой выдачи
    ideal = dcg10(target, target, sizes)
    actual = dcg10(target, score, sizes)
    active = ideal > 0
    return np.mean(actual[active] / ideal[active])
