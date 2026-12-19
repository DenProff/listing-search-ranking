import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from features import numeric_features, text_features
from metric import ndcg10
from model import predict


KEYS = ["search_id", "item_id"]
# Строки сохраняют ведущие нули и лексикографический порядок при равных прогнозах
KEY_TYPES = {name: pl.String for name in KEYS}


def read_data(path):
    df = pl.read_csv(path, schema_overrides=KEY_TYPES, infer_schema_length=10000)
    if "target" in df.columns:
        # Убираем только целые выдачи без действий, внутри остальных сохраняем и нули
        df = df.filter(pl.col("target").max().over("search_id") > 0)
    df = df.sort(KEYS)
    return df.with_columns(group=pl.col("search_id").rle_id())


def group_sizes(df):
    # LightGBM ожидает размеры групп в том же порядке, что и строки с признаками
    return df.group_by("group", maintain_order=True).len()["len"].to_numpy().astype(np.int32)


def validate(train, features):
    # Для каждого разбиения обучение идёт только на предыдущих днях
    for day in (3, 4):
        before = train["day"] < day
        current = train["day"] == day
        past, valid = train.filter(before), train.filter(current)
        sizes = group_sizes(valid)
        print(f"День {day}, выдач с действием {len(sizes)}")
        scores = {"pctr": valid["pctr"].to_numpy()}
        scores.update(predict(
            features.filter(before).to_numpy(), past["target"].to_numpy(), group_sizes(past),
            features.filter(current).to_numpy(), sizes, features.columns,
        ))
        for name, score in scores.items():
            value = ndcg10(valid["target"].to_numpy(), score, sizes)
            print(f"{name:12} {value:.8f}")


def submit(data, output, train, features):
    test = read_data(data / "test.csv.gz")
    print("Считаю признаки для теста")
    candidates = numeric_features(test).hstack(text_features(test))
    print("Обучаю модели на днях 0-4")
    scores = predict(
        features.to_numpy(), train["target"].to_numpy(), group_sizes(train),
        candidates.to_numpy(), group_sizes(test), features.columns,
    )
    template = pl.read_csv(data / "sample_submission.csv", columns=KEYS, schema_overrides=KEY_TYPES)
    predictions = test.select(KEYS).with_columns(score=pl.Series(scores["Ensemble"]))
    # После сортировки теста порядок строк может отличаться от шаблона
    result = template.join(predictions, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(result) != len(test) or not np.isfinite(result["score"].to_numpy()).all():
        raise ValueError("Проверьте пары в шаблоне и прогнозы")

    output.mkdir(parents=True, exist_ok=True)
    csv = output / "submission.csv"
    result.write_csv(csv)
    subprocess.run([
        sys.executable, str(data / "pack_submission.py"), str(csv),
        "--candidates", str(data / "test.csv.gz"), "--output", str(output / "submission-top10.txt"),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description="Ранжирование объявлений в поиске")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Папка с данными и упаковщиком")
    parser.add_argument("--output", type=Path, default=Path("result"), help="Папка для прогнозов")
    parser.add_argument("--validate", action="store_true", help="Только проверка на днях 3 и 4")
    args = parser.parse_args()
    outputs = ["submission.csv", "submission-top10.txt"]
    if not args.validate and any((args.output / f).exists() for f in outputs):
        parser.error("В папке уже есть прогнозы. Укажите другую папку через --output")
    train = read_data(args.data / "train.csv.gz")
    print(f"Считаю признаки для обучения, показов {len(train)}")
    features = numeric_features(train).hstack(text_features(train))
    if args.validate:
        validate(train, features)
    else:
        submit(args.data, args.output, train, features)


if __name__ == "__main__":
    main()
