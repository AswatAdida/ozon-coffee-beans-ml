"""Reproduce the two final Ozon models and verify their serialized artifacts."""

import argparse
import csv
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.inference import (
    CLASSES, MODEL_DIR, POPULARITY_ARTIFACT, PRICE_ARTIFACT, PROBABILITY_COLUMNS,
    load_popularity_model, load_price_model, predict_popularity, predict_price,
)
from src.preprocessing import categorical_features, make_tree_preprocessor, popularity_features, prepare_catboost, price_features

ROOT = MODEL_DIR.parent
DATA = ROOT / "data/processed/coffee_beans_eda.csv"
SPLIT = ROOT / "data/splits/random_split.csv"
REPORTS = ROOT / "reports"
PRICE_OPTIONS = dict(n_estimators=200, max_features=1.0, max_depth=None, min_samples_split=2,
                     min_samples_leaf=1, random_state=42, n_jobs=1)
CAT_OPTIONS = dict(depth=4, iterations=1000, learning_rate=0.1, l2_leaf_reg=3, random_seed=42,
                   verbose=False, allow_writing_files=False)
CLASS_BOUNDS = [(0, 99), (100, 999), (1000, 9999), (10000, None)]
PRICE_ATOL = 1e-9
PROBABILITY_ATOL = 1e-12


def load_training_cards():
    split = pd.read_csv(SPLIT, dtype={"sku": "string"}).set_index("sku")
    assert split.index.is_unique and split.index.notna().all()
    counts = split["split"].value_counts(dropna=False).to_dict()
    assert counts == {"train": 3537, "validation": 758, "test": 758}
    fit_mask = split["split"].isin(["train", "validation"])
    price_order = split.index[fit_mask]  # 03.08 preserves the order of the split file.
    train_index = split.index[split["split"].eq("train")]
    val_index = split.index[split["split"].eq("validation")]
    cat_order = train_index.append(val_index)  # 03.12 concatenates the two parts.
    test_index = split.index[split["split"].eq("test")]
    assert price_order.is_unique and cat_order.is_unique and len(price_order) == len(cat_order) == 4295
    assert set(price_order) == set(cat_order) and price_order.intersection(test_index).empty

    # Scan SKU for integrity; collect feature and label values only for fit rows.
    fit_skus = set(price_order)
    columns = ["sku", *popularity_features, "popularity_class", "reviews_count"]
    selected = StringIO()
    writer = csv.writer(selected)
    writer.writerow(columns)
    seen = set()
    with DATA.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            sku = row["sku"]
            assert sku and sku not in seen
            seen.add(sku)
            if sku in fit_skus:
                writer.writerow([row[name] for name in columns])
    assert seen == set(split.index)
    selected.seek(0)
    cards = pd.read_csv(selected, dtype={"sku": "string"}).set_index("sku")
    assert cards.index.is_unique and set(cards.index) == fit_skus
    assert len(set(price_features)) == 14 and len(set(popularity_features)) == 15
    assert popularity_features == [*price_features, "price"]
    assert set(popularity_features).isdisjoint({"popularity_class", "reviews_count", "reviews_was_missing"})
    assert np.isfinite(cards["price"]).all() and cards["price"].gt(0).all()
    reviews = cards["reviews_count"]
    assert np.isfinite(reviews).all() and reviews.ge(0).all() and reviews.mod(1).eq(0).all()
    expected = np.searchsorted([low for low, _ in CLASS_BOUNDS[1:]], reviews, side="right")
    np.testing.assert_array_equal(cards["popularity_class"], expected)
    assert sorted(cards["popularity_class"].unique()) == list(CLASSES)
    return cards.loc[price_order], cards.loc[cat_order], cards.loc[val_index], counts


def make_fixture(fit, validation):
    ordinary = validation.dropna(subset=popularity_features).iloc[:3]
    assert len(ordinary) == 3
    frame = ordinary[popularity_features].astype(object).reset_index(drop=True)
    numeric_missing = frame.iloc[0].copy()
    numeric_missing["weight_g_actual"] = None
    categorical_missing = frame.iloc[1].copy()
    categorical_missing["brand"] = None
    unknown_brand = frame.iloc[2].copy()
    unknown_brand["brand"] = "__03_18_BRAND_NOT_IN_TRAINING__"
    assert not fit["brand"].eq(unknown_brand["brand"]).any()
    frame = pd.concat([frame, pd.DataFrame([numeric_missing, categorical_missing, unknown_brand])],
                      ignore_index=True)
    return frame, ordinary.index.tolist()


def assert_output_schema(price, popularity):
    assert np.isfinite(price).all() and price.ge(0).all()
    assert popularity.columns.tolist() == ["popularity_class", *PROBABILITY_COLUMNS]
    assert popularity["popularity_class"].isin(CLASSES).all()
    probabilities = popularity[PROBABILITY_COLUMNS].to_numpy()
    assert np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=PROBABILITY_ATOL, rtol=0)


def verify_roundtrip(stage):
    fixture = json.loads((stage / "roundtrip_fixture.json").read_text(encoding="utf-8"))
    cards = pd.DataFrame(fixture["cards"])
    forest, catboost = load_price_model(stage), load_popularity_model(stage)
    prices = predict_price(forest, cards)
    popularity = predict_popularity(catboost, cards)
    assert_output_schema(prices, popularity)
    np.testing.assert_allclose(prices, fixture["price"], atol=PRICE_ATOL, rtol=0)
    np.testing.assert_array_equal(popularity["popularity_class"], fixture["class"])
    np.testing.assert_allclose(popularity[PROBABILITY_COLUMNS], fixture["probability"],
                               atol=PROBABILITY_ATOL, rtol=0)

    reordered = cards.iloc[:, ::-1].assign(extra_column="ignored")
    pd.testing.assert_series_equal(predict_price(forest, reordered), prices)
    pd.testing.assert_frame_equal(predict_popularity(catboost, reordered), popularity)
    np.testing.assert_allclose(predict_price(forest, fixture["cards"]), prices, atol=PRICE_ATOL, rtol=0)
    pd.testing.assert_frame_equal(predict_popularity(catboost, fixture["cards"]), popularity)

    for index, card in enumerate(fixture["cards"]):
        one_price = predict_price(forest, card)
        one_popularity = predict_popularity(catboost, card)
        assert_output_schema(one_price, one_popularity)
        np.testing.assert_allclose(one_price.iloc[0], prices.iloc[index], atol=PRICE_ATOL, rtol=0)
        np.testing.assert_array_equal(one_popularity["popularity_class"], [popularity.iloc[index, 0]])
        np.testing.assert_allclose(one_popularity[PROBABILITY_COLUMNS], popularity[PROBABILITY_COLUMNS].iloc[[index]],
                                   atol=PROBABILITY_ATOL, rtol=0)

    for predict, model, missing in [
        (predict_price, forest, "weight_g_actual"), (predict_popularity, catboost, "price"),
    ]:
        try:
            predict(model, cards.drop(columns=missing))
        except ValueError as error:
            assert f"Отсутствуют обязательные признаки: {missing}" == str(error)
        else:
            raise AssertionError(f"Пропущен обязательный признак {missing}")

    probabilities = popularity[PROBABILITY_COLUMNS].to_numpy()
    print(json.dumps({
        "rows": len(cards), "price_max_diff": float(np.max(np.abs(prices - fixture["price"]))),
        "probability_max_diff": float(np.max(np.abs(probabilities - fixture["probability"]))),
        "probability_sum_max_diff": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
    }))


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def file_reference(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum(path)}


def historical_metrics(filename, key, primary_flag):
    path = REPORTS / filename
    table = pd.read_csv(path).set_index("configuration_id")
    row = table.loc[key]
    assert bool(row[primary_flag])
    metrics = {name: float(value) for name, value in row.items()
               if name.startswith("test_") and pd.notna(value)}
    assert metrics and all(np.isfinite(value) for value in metrics.values())
    return row, {"status": "historical_test_A_from_final_evaluation", "source": file_reference(path),
                 "metrics": metrics}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def artifact_metadata(path):
    return {"path": f"models/{path.name}", "size_bytes": path.stat().st_size, "sha256": checksum(path)}


def write_report(path, artifacts, checks, fixture_skus):
    lines = [
        "# 03.18. Проверка сохранения финальных моделей",
        "",
        "Обе конфигурации обучены на 4295 карточках train + validation разбиения A. "
        "Test использован только как список SKU для проверки исключения из обучения. "
        "Нового тестирования нет. Метрики test в models/metadata.json перенесены из 03.08 и 03.12.",
        "",
        "Команда из корня проекта",
        "",
        "```bash",
        ".venv/bin/python -m src.train_final_models",
        "```",
        "",
        f"Новый процесс загрузил обе модели и проверил {checks['rows']} входов: "
        f"три исходные карточки validation (SKU {', '.join(fixture_skus)}) и три варианта "
        "с числовым пропуском, категориальным пропуском и неизвестным брендом.",
        "",
        f"- Цена в рублях. Допуск atol={PRICE_ATOL:g}, rtol=0. "
        f"Максимальная разность до и после загрузки {checks['price_max_diff']:.3g} ₽.",
        f"- Классы совпали точно. Вероятности в порядке [0, 1, 2, 3]. "
        f"Допуск atol={PROBABILITY_ATOL:g}, rtol=0. "
        f"Максимальная разность {checks['probability_max_diff']:.3g}. "
        f"Максимальное отклонение суммы от 1 — {checks['probability_sum_max_diff']:.3g}.",
        "- Цены конечны и неотрицательны. Вероятности конечны и лежат в [0, 1].",
        "- Одиночные карточки и пакет совпадают. Проверены DataFrame, список словарей и один словарь.",
        "- Лишний столбец и обратный порядок столбцов сохраняют прогнозы.",
        "- При отсутствии weight_g_actual для цены и price для классификации получена ожидаемая ошибка.",
        "",
        "| Артефакт | Байт | MiB |",
        "|---|---:|---:|",
    ]
    for artifact in artifacts:
        size = artifact["size_bytes"]
        lines.append(f"| {artifact['path']} | {size} | {size / 2**20:.3f} |")
    largest = max(item["size_bytes"] for item in artifacts)
    lines += [
        "",
        "Для обычного Git GitHub предупреждает о файлах свыше 50 MiB и блокирует файлы свыше 100 MiB.",
        ("Оба артефакта ниже порога предупреждения. Git LFS по этим лимитам не требуется."
         if largest <= 50 * 2**20 else "Перед публикацией нужно учесть размер бинарных файлов."),
        "[Лимиты файлов GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)",
        "",
        "Для сервиса загрузите модели один раз через src.inference. Передавайте известную цену "
        "карточки в predict_popularity. Joblib-артефакт загружайте из доверенного источника.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_save():
    price_train, cat_train, validation, counts = load_training_cards()
    _, price_history = historical_metrics("price_regression_final_metrics.csv", "rf_log_tuned", "is_primary")
    cat_row, cat_history = historical_metrics("popularity_classification_final_metrics.csv",
                                               "catboost_tuned", "is_final_model")
    assert json.loads(cat_row["hyperparameters"]) == {**CAT_OPTIONS, "thread_count": "min(4, joblib.cpu_count())"}
    reg_grid = pd.read_csv(REPORTS / "price_regression_tuning_best_params.csv").set_index("variant")
    tuned = json.loads(reg_grid.loc["rf_log", "params"])
    assert tuned == {name: PRICE_OPTIONS[name] for name in
                     ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf")}

    forest = Pipeline([
        ("preprocessing", make_tree_preprocessor("price")),
        ("model", RandomForestRegressor(**PRICE_OPTIONS)),
    ])
    forest.fit(price_train[price_features], np.log1p(price_train["price"]))
    actual_cat_options = {**CAT_OPTIONS, "thread_count": min(4, joblib.cpu_count())}
    catboost = CatBoostClassifier(**actual_cat_options)
    prepared = prepare_catboost(cat_train[popularity_features], "popularity")
    catboost.fit(prepared, cat_train["popularity_class"].astype(int), cat_features=categorical_features)
    assert forest.feature_names_in_.tolist() == price_features
    assert catboost.feature_names_ == popularity_features
    np.testing.assert_array_equal(catboost.classes_, CLASSES)

    cards, fixture_skus = make_fixture(cat_train, validation)
    price = predict_price(forest, cards)
    popularity = predict_popularity(catboost, cards)
    assert_output_schema(price, popularity)
    reference = validation.loc[fixture_skus]
    np.testing.assert_allclose(price.iloc[:3], np.expm1(forest.predict(reference[price_features])).clip(min=0),
                               atol=PRICE_ATOL, rtol=0)
    prepared = prepare_catboost(reference, "popularity")
    np.testing.assert_array_equal(popularity["popularity_class"].iloc[:3],
                                  np.asarray(catboost.predict(prepared)).ravel())
    np.testing.assert_allclose(popularity[PROBABILITY_COLUMNS].iloc[:3], catboost.predict_proba(prepared),
                               atol=PROBABILITY_ATOL, rtol=0)

    MODEL_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=MODEL_DIR) as directory:
        stage = Path(directory)
        joblib.dump(forest, stage / PRICE_ARTIFACT, compress=3)
        catboost.save_model(str(stage / POPULARITY_ARTIFACT), format="cbm")
        write_json(stage / "roundtrip_fixture.json", {
            "cards": cards.astype(object).where(cards.notna(), None).to_dict("records"),
            "price": price.tolist(), "class": popularity["popularity_class"].tolist(),
            "probability": popularity[PROBABILITY_COLUMNS].to_numpy().tolist(),
        })
        result = subprocess.run(
            [sys.executable, "-m", "src.train_final_models", "--verify-roundtrip", str(stage)],
            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
        )
        checks = json.loads(result.stdout)
        artifacts = [artifact_metadata(stage / name) for name in (PRICE_ARTIFACT, POPULARITY_ARTIFACT)]
        metadata = {
            "stage": "03.18",
            "versions": {"python": platform.python_version(), **{
                name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "joblib")
            }},
            "training": {
                "experiment": "A", "parts": ["train", "validation"], "n_cards": len(price_train),
                "split_counts": counts, "dataset": file_reference(DATA), "assignment": file_reference(SPLIT),
                "preprocessing": file_reference(ROOT / "src/preprocessing.py"),
            },
            "price": {
                "configuration_id": "rf_log_tuned", "configuration_source": "notebooks/03_08_price_regression_final.ipynb",
                "artifact": artifacts[0], "model_params": forest.named_steps["model"].get_params(),
                "features": price_features, "preprocessor": "make_tree_preprocessor('price')",
                "fit_target": "log1p(price)", "output": "expm1(prediction).clip(min=0), RUB",
                "row_order": "random_split.csv filtered to train and validation in file order",
                "ordered_sku_sha256": sha256("\n".join(price_train.index).encode()).hexdigest(),
                "historical_test": price_history,
            },
            "popularity": {
                "configuration_id": "catboost_tuned",
                "configuration_source": "notebooks/03_12_popularity_classification_final.ipynb",
                "artifact": artifacts[1], "model_params": actual_cat_options,
                "thread_count_rule": "min(4, joblib.cpu_count())",
                "features": popularity_features, "categorical_features": categorical_features,
                "preprocessor": "prepare_catboost(frame, 'popularity')",
                "class_order": list(CLASSES), "probability_columns": PROBABILITY_COLUMNS,
                "class_bounds_source": "notebooks/02_eda_clean.ipynb",
                "class_bounds": [
                    {"class": label, "min_reviews_inclusive": lower, "max_reviews_inclusive": upper}
                    for label, (lower, upper) in zip(CLASSES, CLASS_BOUNDS)
                ],
                "row_order": "train followed by validation, each in random_split.csv file order",
                "ordered_sku_sha256": sha256("\n".join(cat_train.index).encode()).hexdigest(),
                "historical_test": cat_history,
            },
        }
        write_json(stage / "metadata.json", metadata)
        report = "final_model_roundtrip_review.md"
        write_report(stage / report, artifacts, checks, fixture_skus)
        for name in (PRICE_ARTIFACT, POPULARITY_ARTIFACT, "metadata.json"):
            (stage / name).replace(MODEL_DIR / name)
        (stage / report).replace(REPORTS / report)
    print(json.dumps({"artifacts": artifacts, "roundtrip": checks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-roundtrip", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify_roundtrip:
        verify_roundtrip(args.verify_roundtrip)
    else:
        train_and_save()
