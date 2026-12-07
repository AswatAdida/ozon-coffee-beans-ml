"""Наборы признаков EDA и предобработка для моделей."""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

Task = Literal["price", "popularity"]
UNKNOWN_CATEGORY = "Unknown"

common_features = [
    "weight_g_actual", "units_in_pack", "segment", "brand", "roast_group",
    "bean_composition", "arabica_percent", "taste_group", "origin_group",
    "origin_countries_count", "manufacturer_country", "shelf_life_days",
    "min_temperature", "max_temperature",
]
numeric_features = [
    "weight_g_actual", "units_in_pack", "arabica_percent", "origin_countries_count",
    "shelf_life_days", "min_temperature", "max_temperature",
]
categorical_features = [
    "segment", "brand", "roast_group", "bean_composition", "taste_group",
    "origin_group", "manufacturer_country",
]

price_features = common_features.copy()
popularity_features = [*common_features, "price"]
_features_by_task = {"price": price_features, "popularity": popularity_features}


def _categorical_as_object(frame: pd.DataFrame) -> pd.DataFrame:
    """Привести pandas StringDtype и pd.NA к строкам object и np.nan."""
    values = frame.astype("string").astype(object)
    return values.where(values.notna(), np.nan)


def _make_preprocessor(task: Task, *, scale: bool) -> ColumnTransformer:
    features = _features_by_task[task]
    numeric_columns = [column for column in features if column in numeric_features or column == "price"]
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("as_object", FunctionTransformer(_categorical_as_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value=UNKNOWN_CATEGORY)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ]
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            ("categorical", Pipeline(categorical_steps), categorical_features.copy()),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def make_linear_preprocessor(task: Task) -> ColumnTransformer:
    """Создать преобразователь с масштабированием числовых признаков."""
    return _make_preprocessor(task, scale=True)


def make_tree_preprocessor(task: Task) -> ColumnTransformer:
    """Создать преобразователь с сохранением масштаба числовых признаков."""
    return _make_preprocessor(task, scale=False)


def prepare_catboost(frame: pd.DataFrame, task: Task) -> pd.DataFrame:
    """Выбрать признаки и заполнить только категориальные пропуски."""
    prepared = frame.loc[:, _features_by_task[task]].copy()
    for column in categorical_features:
        prepared[column] = prepared[column].astype("string").fillna(UNKNOWN_CATEGORY).astype(object)
    return prepared
