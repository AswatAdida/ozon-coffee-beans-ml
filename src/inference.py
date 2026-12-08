"""Load the final models and predict from raw product-card features."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import categorical_features, popularity_features, prepare_catboost, price_features

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
PRICE_ARTIFACT = "rf_log_tuned.joblib"
POPULARITY_ARTIFACT = "catboost_tuned.cbm"
CLASSES = (0, 1, 2, 3)
PROBABILITY_COLUMNS = [f"proba_{label}" for label in CLASSES]
Cards: TypeAlias = pd.DataFrame | Mapping[str, object] | Sequence[Mapping[str, object]]


def load_price_model(model_dir: str | Path = MODEL_DIR) -> Pipeline:
    """Load the project RF pipeline from a trusted local artifact."""
    return joblib.load(Path(model_dir) / PRICE_ARTIFACT)


def load_popularity_model(model_dir: str | Path = MODEL_DIR) -> CatBoostClassifier:
    """Load the native CatBoost model and check its feature and class schemas."""
    model = CatBoostClassifier()
    model.load_model(str(Path(model_dir) / POPULARITY_ARTIFACT))
    if model.feature_names_ != popularity_features or sorted(model.classes_.tolist()) != list(CLASSES):
        raise ValueError("Артефакт CatBoost не соответствует схеме признаков или классов.")
    return model


def _feature_frame(cards: Cards, features: list[str]) -> pd.DataFrame:
    if isinstance(cards, pd.DataFrame):
        frame = cards
    elif isinstance(cards, Mapping):
        frame = pd.DataFrame([cards])
    else:
        frame = pd.DataFrame(cards)
    if not len(frame):
        raise ValueError("Передайте хотя бы одну карточку.")
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError("Отсутствуют обязательные признаки: " + ", ".join(missing))
    frame = frame.loc[:, features].copy()
    if not frame.columns.is_unique:
        raise ValueError("Вход содержит повторяющиеся обязательные столбцы.")
    # Raw API records can represent numeric nulls with None or pd.NA.
    # Preserve missing values and let the existing model preprocessors handle them.
    for name in features:
        if name not in categorical_features:
            frame[name] = pd.to_numeric(frame[name]).astype(float)
    return frame


def predict_price(model: Pipeline, cards: Cards) -> pd.Series:
    """Return one price in RUB per card, preserving the input row order and index."""
    frame = _feature_frame(cards, price_features)
    prices = np.expm1(model.predict(frame)).clip(min=0)
    return pd.Series(prices, index=frame.index, name="price_rub")


def predict_popularity(model: CatBoostClassifier, cards: Cards) -> pd.DataFrame:
    """Return class and proba_0…proba_3; the input price is the card's known price."""
    frame = _feature_frame(cards, popularity_features)
    prepared = prepare_catboost(frame, "popularity")
    model_classes = model.classes_.tolist()
    order = [model_classes.index(label) for label in CLASSES]
    probabilities = model.predict_proba(prepared)[:, order]
    result = pd.DataFrame(probabilities, index=frame.index, columns=PROBABILITY_COLUMNS)
    result.insert(0, "popularity_class", np.asarray(model.predict(prepared)).ravel().astype(int))
    return result
