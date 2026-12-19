import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from metric import dcg10

# Семь потоков использовались при обучении итоговой модели
THREADS = int(os.environ.get("RANKING_THREADS", min(7, os.cpu_count() or 1)))
if THREADS < 1:
    raise ValueError("RANKING_THREADS должно быть положительным числом")

PARAMS = dict(
    learning_rate=0.07, num_leaves=12, min_data_in_leaf=200, lambda_l2=5,
    feature_fraction=0.85, seed=42, num_threads=THREADS, force_col_wise=True, verbosity=-1,
)


def fit_models(x, y, sizes):
    # Индекс в label_gain равен target, поэтому контакт с меткой 3 даёт выигрыш 3
    rank_data = lgb.Dataset(x, label=y, group=sizes)
    yield "LambdaRank", lgb.train(
        dict(PARAMS, objective="lambdarank", label_gain=[0, 1, 2, 3],
             lambdarank_truncation_level=13),
        rank_data, num_boost_round=80,
    )

    # Для экспоненциальной шкалы XE_NDCG кодируем контакт уровнем 2
    # При расчёте NDCG@10 используем исходную метку 3
    levels = np.minimum(y, 2)
    yield "XE_NDCG", lgb.train(
        dict(PARAMS, objective="rank_xendcg"),
        lgb.Dataset(x, label=levels, group=sizes), num_boost_round=160,
    )

    # Вторая настройка LambdaRank подобрана вместе с остальными моделями на днях 1–3
    yield "LambdaRank CV", lgb.train(
        dict(PARAMS, objective="lambdarank", label_gain=[0, 1, 2, 3],
             lambdarank_truncation_level=13, learning_rate=0.06, num_leaves=15,
             min_data_in_leaf=500, lambda_l2=11, feature_fraction=0.9),
        lgb.Dataset(x, label=y, group=sizes), num_boost_round=120,
    )


def yeti_scores(x, y, sizes, candidates, columns):
    train = pd.DataFrame(x, columns=columns)
    test = pd.DataFrame(candidates, columns=columns)
    for frame in (train, test):
        frame["category"] = frame["category"].astype("int32")

    model = CatBoostRanker(
        loss_function="YetiRank:permutations=2", iterations=160, depth=7,
        learning_rate=0.11, l2_leaf_reg=2, random_seed=42, thread_count=THREADS,
        border_count=64, one_hot_max_size=50, bootstrap_type="Bernoulli",
        subsample=0.8, allow_writing_files=False, verbose=False,
    )
    # Учитываем разное число действий в выдачах через идеальный DCG
    labels = y / np.repeat(dcg10(y, y, sizes), sizes)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    model.fit(train, labels, group_id=groups, cat_features=["category"])
    return model.predict(test, thread_count=THREADS)


def standardize(score, sizes):
    """Приводим оценки моделей к общей шкале отдельно в каждой выдаче"""
    starts = np.cumsum(sizes) - sizes
    mean = np.add.reduceat(score, starts) / sizes
    centered = score - np.repeat(mean, sizes)
    std = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
    # При одинаковых оценках, в том числе в выдаче из одной строки, получим нули
    return centered / np.repeat(std + 1e-10, sizes)


def predict(x, y, sizes, candidates, candidate_sizes, columns):
    scores = {}
    for name, model in fit_models(x, y, sizes):
        raw = model.predict(candidates, raw_score=True, num_threads=THREADS)
        scores[name] = standardize(raw, candidate_sizes)
    raw = yeti_scores(x, y, sizes, candidates, columns)
    scores["YetiRank"] = standardize(raw, candidate_sizes)

    # Внутри каждой пары модели имеют одинаковый вес
    first = (scores["LambdaRank"] + scores["XE_NDCG"]) / 2
    second = (scores["LambdaRank CV"] + scores["YetiRank"]) / 2
    scores["Ensemble"] = 0.25 * first + 0.75 * second
    return scores
