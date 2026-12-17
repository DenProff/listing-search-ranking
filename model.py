import lightgbm as lgb
import numpy as np

PARAMS = dict(
    learning_rate=0.07, num_leaves=12, min_data_in_leaf=200, lambda_l2=5,
    feature_fraction=0.85, seed=42, num_threads=7, force_col_wise=True, verbosity=-1,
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


def standardize(score, sizes):
    """Приводим оценки моделей к общей шкале отдельно в каждой выдаче"""
    starts = np.cumsum(sizes) - sizes
    mean = np.add.reduceat(score, starts) / sizes
    centered = score - np.repeat(mean, sizes)
    std = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
    # При одинаковых оценках, в том числе в выдаче из одной строки, получим нули
    return centered / np.repeat(std + 1e-10, sizes)


def predict(x, y, sizes, candidates, candidate_sizes):
    scores = {}
    for name, model in fit_models(x, y, sizes):
        raw = model.predict(candidates, raw_score=True, num_threads=PARAMS["num_threads"])
        scores[name] = standardize(raw, candidate_sizes)
    scores["Ensemble"] = np.mean(list(scores.values()), axis=0)
    return scores
