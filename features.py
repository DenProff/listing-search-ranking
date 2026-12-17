import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import polars as pl
from rapidfuzz import fuzz


def numeric_features(df):
    pctr = pl.col("pctr")
    # log1p сохраняет нулевые цены и уменьшает влияние дорогих объявлений
    price = pl.col("price").log1p()
    age = pl.col("item_age_days").log1p()
    median = price.median().over("group")
    user_gap = pl.col("price_vs_user_logcat_median_7d")
    distance = user_gap.abs()
    views = pl.col("user_logcat_views_7d")
    size = pl.len().over("group")
    # Для price_peers берём медиану цен среди лидеров по pctr в этой выдаче
    top_price = pl.when(pctr.rank(descending=True).over("group") <= 8).then(price)
    df = df.with_columns(top_price=top_price)
    return df.select(
        "pctr", "category", "price", "item_age_days",
        "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
        "user_logcat_views_7d", "user_logcat_view_share_7d", "user_item_hours_since_view",
        "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
        group_size=size,
        pctr_rank=pctr.rank(descending=True).over("group"),
        pctr_gap=pctr.max().over("group") - pctr,
        pctr_relative=pctr / (pctr.mean().over("group") + 1e-6),
        pctr_std=pctr.std().over("group"),
        pctr_z=(pctr - pctr.mean().over("group")) / (pctr.std().over("group") + 1e-6),
        pctr_to_median=pctr - pctr.median().over("group"),
        price_gap=price - median,
        abs_price_gap=(price - median).abs(),
        price_rank=price.rank().over("group") / size,
        price_std=price.std().over("group"),
        price_z=(price - price.mean().over("group")) / (price.std().over("group") + 1e-6),
        price_peers=price - pl.col("top_price").median().over("group"),
        end_price=pl.col("price") % 10,
        price_count=pl.len().over("group", "price"),
        age_gap=age - age.median().over("group"),
        age_rank=age.rank().over("group") / size,
        user_distance=distance,
        distance_rank=distance.rank().over("group"),
        user_dist_relative=distance - distance.median().over("group"),
        views_rank=views.rank(descending=True).over("group"),
        user_recent_rank=pl.col("user_logcat_hours_since_view").rank().over("group"),
        user_share_item=pl.col("user_item_views_7d") / (views + 1),
        same_view_count_share=pl.len().over("group", "user_logcat_views_7d") / size,
    ).cast(pl.Float32)


# "PS5" и "ps 5" должны разбиваться на одинаковые части
WORDS = re.compile(r"[а-яa-z]+|\d+")


@lru_cache(maxsize=50000)
def tokens(text):
    return WORDS.findall(text.lower().replace("ё", "е"))


def compare_text(q, t, title):
    left, right = "".join(q), "".join(t)
    numbers = {s for s in q if s.isdigit()}
    matches = len(set(q).intersection(t))

    # Для каждого слова запроса ищем самое похожее слово в заголовке
    soft = [max((fuzz.ratio(word, w) for w in t), default=0) for word in q]
    return (
        len(q), len(title), len(t), sum(ch.isupper() for ch in title),
        sum(word.isdigit() for word in t), len(title) - len(right),
        matches / max(len(set(q)), 1), matches / max(len(set(t)), 1),
        len(numbers.intersection(t)) / len(numbers) if numbers else np.nan,
        fuzz.ratio(left, right), fuzz.partial_ratio(left, right),
        sum(soft) / max(1, len(q)), min(soft, default=0),
        right.find(left) if left else -1,
        fuzz.token_set_ratio(" ".join(q), " ".join(t)),
        fuzz.token_sort_ratio(" ".join(q), " ".join(t)),
    )


def trigrams(words):
    line = "".join(words)
    return {line[i:i + 3] for i in range(len(line) - 2)}


def local_matches(query, titles):
    """Редким совпадениям внутри выдачи даём больший вес"""
    counts = Counter(w for words in titles for w in words)
    n = len(titles)
    # Добавка 0,1 оставляет ненулевой вес даже у слов из всех заголовков
    weights = {w: math.log((n + 1) / (counts[w] + 1)) + 0.1
               for w in sorted(query)}
    total = sum(weights.values()) or 1
    for words in titles:
        matched = [w for w in weights if w in words]
        gain = sum(weights[w] for w in matched)
        rare = sum(weights[w] for w in matched if counts[w] < n / 2)
        yield gain / total, len(matched) / max(len(words), 1), rare


def text_features(df):
    names = [
        "query_words", "title_length", "title_words", "uppercase", "title_numbers",
        "separators", "query_coverage", "title_coverage", "number_coverage",
        "similarity", "partial", "mean_match", "worst_match", "query_position",
        "set_ratio", "sort_ratio", "idf_coverage", "prefix_precision", "rare_prefix",
        "trigram_coverage", "trigram_precision", "rare_trigram",
    ]
    values = np.empty((len(df), len(names)), dtype=np.float32)
    queries = df["query"].fill_null("").to_list()
    titles = df["title"].fill_null("").to_list()
    starts = np.flatnonzero(df["group"].is_first_distinct().to_numpy())
    for start, stop in zip(starts, [*starts[1:], len(df)]):
        # У всех объявлений одной выдачи общий запрос
        query = tokens(queries[start])
        words = [tokens(t) for t in titles[start:stop]]
        # Начала слов сглаживают разницу в окончаниях, тройки букв помогают при опечатках
        prefixes = local_matches({w[:4] for w in query}, [{w[:4] for w in t} for t in words])
        chars = local_matches(trigrams(query), [trigrams(t) for t in words])
        for i, (t, prefix, char) in enumerate(zip(words, prefixes, chars), start):
            values[i] = (*compare_text(query, t, titles[i]), *prefix, *char)

    text = pl.DataFrame(values, schema=names, orient="row")
    match = pl.col("mean_match")
    price = pl.col("price").log1p()

    # Для сравнения цен берём заголовки в пределах 5 баллов от лучшего совпадения
    similar = pl.when(match >= match.max().over("group") - 5).then(price)
    items = df.select("group", "title", "price").hstack(text).with_columns(similar=similar)
    gap = price - pl.col("similar").median().over("group")
    return items.with_columns(
        title_count=pl.len().over("group", "title"),
        match_gap=match.max().over("group") - match,
        match_avg=match - match.mean().over("group"),
        length_gap=pl.col("title_length") - pl.col("title_length").median().over("group"),
        match_rank=match.rank(descending=True).over("group"),
        coverage_mean=pl.col("query_coverage").mean().over("group"),
        similarity_rank=pl.col("similarity").rank(descending=True).over("group"),
        idf_rank=pl.col("idf_coverage").rank(descending=True).over("group"),
        set_ratio_rank=pl.col("set_ratio").rank(descending=True).over("group"),
        sort_ratio_rank=pl.col("sort_ratio").rank(descending=True).over("group"),
        trigram_rank=pl.col("trigram_coverage").rank(descending=True).over("group"),
        precision_rank=pl.col("trigram_precision").rank(descending=True).over("group"),
        rare_rank=pl.col("rare_trigram").rank(descending=True).over("group"),
        price_similar=gap,
        abs_price_similar=gap.abs(),
    ).drop("group", "title", "price", "similar", "sort_ratio").cast(pl.Float32)
