"""Локальная демонстрация финальных моделей Ozon Coffee Beans ML."""

import json
import math
from pathlib import Path

import streamlit as st

from src.inference import (
    CLASSES, MODEL_DIR, POPULARITY_ARTIFACT, PRICE_ARTIFACT, PROBABILITY_COLUMNS,
    load_popularity_model, load_price_model, predict_popularity, predict_price,
)
from src.preprocessing import categorical_features, popularity_features

ROOT = Path(__file__).resolve().parent
METADATA = MODEL_DIR / "metadata.json"
CATALOG = ROOT / "app_data/service_catalog.json"
UNSPECIFIED = "Не указано"
UNSPECIFIED_ROAST = "Не указана"
CLASS_LABELS = ["Низкая", "Умеренная", "Высокая", "Очень высокая"]
LABELS = {
    "weight_g_actual": "Общий вес кофе, г",
    "units_in_pack": "Количество упаковок, шт.",
    "brand": "Бренд",
    "roast_group": "Степень обжарки",
    "bean_composition": "Состав кофе",
    "arabica_percent": "Доля арабики, %",
    "taste_group": "Интенсивность вкуса",
    "origin_group": "Происхождение зёрен",
    "origin_countries_count": "Количество стран происхождения",
    "manufacturer_country": "Страна производства",
    "shelf_life_days": "Срок годности, дней",
    "min_temperature": "Минимальная температура хранения, °C",
    "max_temperature": "Максимальная температура хранения, °C",
    "price": "Известная цена карточки, ₽",
}


@st.cache_resource
def get_models():
    return load_price_model(), load_popularity_model()


@st.cache_data
def catalog_options(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    options, demo = payload.get("categories"), payload.get("demo")
    if not isinstance(options, dict) or set(options) != set(categorical_features) - {"segment"}:
        raise ValueError("Некорректный набор категориальных признаков.")
    if not isinstance(demo, dict) or set(demo) != set(popularity_features):
        raise ValueError("Некорректный набор признаков примера.")
    return options, demo


def set_form(values):
    for key in LABELS:
        default = UNSPECIFIED if key in categorical_features else ""
        st.session_state[key] = values.get(key) or default
    roast = values.get("roast_group")
    st.session_state["roast_group"] = roast or UNSPECIFIED_ROAST
    st.session_state["loaded_unspecified_roast"] = roast == UNSPECIFIED_ROAST
    st.session_state["custom_brand"] = ""
    st.session_state.pop("prediction", None)


def numeric_value(key, errors):
    raw = st.session_state[key].strip()
    if not raw:
        return None
    try:
        value = float(raw.replace(",", "."))
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        errors.append(f"«{LABELS[key]}» — введите конечное число.")
        return None

    if key in {"weight_g_actual", "price"} and value <= 0:
        errors.append(f"«{LABELS[key]}» — значение должно быть больше нуля.")
    if key in {"units_in_pack", "shelf_life_days"} and (value <= 0 or not value.is_integer()):
        errors.append(f"«{LABELS[key]}» — введите положительное целое число.")
    if key == "origin_countries_count" and (value < 0 or not value.is_integer()):
        errors.append(f"«{LABELS[key]}» — введите целое число от 0.")
    if key == "arabica_percent" and not 0 <= value <= 100:
        errors.append("Доля арабики должна быть от 0 до 100%.")
    return value


def card_from_form():
    errors = []
    card = {}
    for key in LABELS:
        if key in categorical_features:
            value = st.session_state[key]
            card[key] = None if value == UNSPECIFIED else value
        else:
            card[key] = numeric_value(key, errors)

    roast = st.session_state["roast_group"]
    if roast != UNSPECIFIED_ROAST:
        st.session_state["loaded_unspecified_roast"] = False
    elif not st.session_state["loaded_unspecified_roast"]:
        card["roast_group"] = None

    card["brand"] = st.session_state["custom_brand"].strip() or card["brand"]
    weight = card["weight_g_actual"]
    # Сегменты из parsing/clean_dataset.py. При неизвестном весе сегмент также неизвестен.
    card["segment"] = None if weight is None else (
        "sample" if weight < 100 else "bulk" if weight > 10_000 else "consumer"
    )
    low, high = card["min_temperature"], card["max_temperature"]
    if low is not None and high is not None and low > high:
        errors.append("Минимальная температура хранения не может быть выше максимальной.")
    return {feature: card[feature] for feature in popularity_features}, errors


def format_number(value, decimals=0):
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def class_ranges(metadata):
    bounds = metadata["popularity"]["class_bounds"]
    assert tuple(metadata["popularity"]["class_order"]) == CLASSES
    assert [item["class"] for item in bounds] == list(CLASSES)
    assert metadata["popularity"]["probability_columns"] == PROBABILITY_COLUMNS
    return [
        (f"{format_number(item['min_reviews_inclusive'])}–{format_number(item['max_reviews_inclusive'])}"
         if item["max_reviews_inclusive"] is not None
         else f"от {format_number(item['min_reviews_inclusive'])}")
        for item in bounds
    ]


def field(key, options):
    if key == "roast_group":
        choices = [UNSPECIFIED_ROAST, *(value for value in options[key] if value != UNSPECIFIED_ROAST)]
        st.selectbox(LABELS[key], choices, key=key)
    elif key in options:
        st.selectbox(LABELS[key], [UNSPECIFIED, *options[key]], key=key)
    else:
        st.text_input(LABELS[key], key=key, placeholder=UNSPECIFIED)


def main():
    st.set_page_config(page_title="Ozon Coffee Beans ML", layout="centered")
    st.title("Ozon Coffee Beans ML")
    st.write("Оценка цены упаковки и класса популярности зернового кофе.")

    required = [MODEL_DIR / PRICE_ARTIFACT, MODEL_DIR / POPULARITY_ARTIFACT, METADATA]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        st.error("Отсутствуют файлы в папке models: " + ", ".join(missing))
        st.write("Восстановите артефакты из корня проекта и перезапустите приложение.")
        st.code(".venv/bin/python -m src.train_final_models", language="bash")
        return

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    ranges = class_ranges(metadata)
    try:
        options, demo = catalog_options(CATALOG)
    except (OSError, ValueError) as error:
        st.error(f"Не удалось загрузить справочник карточек из данных проекта. {error}")
        return
    if "brand" not in st.session_state:
        set_form({})

    demo_column, reset_column = st.columns(2)
    demo_column.button("Заполнить пример", on_click=set_form, args=(demo,), width="stretch")
    reset_column.button("Сбросить форму", on_click=set_form, args=({},), width="stretch")
    st.caption("Пример заполняет форму характеристиками одной упаковки зернового кофе.")

    with st.form("coffee_card"):
        st.subheader("Характеристики карточки")
        left, right = st.columns(2)
        with left:
            for key in ("brand", "weight_g_actual", "units_in_pack"):
                field(key, options)
        with right:
            for key in ("roast_group", "bean_composition", "arabica_percent"):
                field(key, options)
        st.text_input("Бренд вне списка", key="custom_brand", placeholder="Введите название при необходимости",
                      help="Если поле заполнено, используется это название бренда.")
        with st.expander("Дополнительные характеристики"):
            left, right = st.columns(2)
            with left:
                for key in ("taste_group", "origin_group", "origin_countries_count", "manufacturer_country"):
                    field(key, options)
            with right:
                for key in ("shelf_life_days", "min_temperature", "max_temperature"):
                    field(key, options)
        st.divider()
        field("price", options)
        st.caption("Укажите фактическую цену для оценки популярности. Прогноз цены доступен и без неё.")
        errors_box = st.container()
        submitted = st.form_submit_button("Получить оценку", type="primary", width="stretch")

    if submitted:
        st.session_state.pop("prediction", None)
        card, errors = card_from_form()
        if errors:
            with errors_box:
                for error in errors:
                    st.error(error)
        else:
            price_model, popularity_model = get_models()
            price = float(predict_price(price_model, card).iloc[0])
            popularity = None
            if card["price"] is not None:
                popularity = predict_popularity(popularity_model, card).iloc[0].to_dict()
            st.session_state["prediction"] = (price, popularity)

    if "prediction" in st.session_state:
        price, popularity = st.session_state["prediction"]
        with st.container(border=True):
            st.subheader("Оценка цены упаковки")
            st.metric("Прогноз Random Forest", f"{format_number(price, 2)} ₽")
            st.caption("Ориентир по ценам в исследованном снимке каталога Ozon.")
        with st.container(border=True):
            st.subheader("Оценка популярности")
            if popularity is None:
                st.info("Укажите известную цену товара и отправьте форму для оценки популярности.")
            else:
                label = int(popularity["popularity_class"])
                st.metric("Прогноз CatBoost", CLASS_LABELS[label])
                st.caption(f"Класс {label} · {ranges[label]} отзывов")
                for index, column in enumerate(PROBABILITY_COLUMNS):
                    probability = float(popularity[column])
                    st.progress(probability, text=f"{CLASS_LABELS[index]} · {ranges[index]} отзывов "
                                                   f"— {format_number(probability * 100, 2)}%")
                st.caption("Классы отражают накопленное число отзывов. Продажи и будущий спрос не оцениваются.")

    with st.expander("О моделях"):
        n_total = sum(metadata["training"]["split_counts"].values())
        n_fit = metadata["training"]["n_cards"]
        rp = metadata["price"]["historical_test"]["metrics"]
        cp = metadata["popularity"]["historical_test"]["metrics"]
        st.write(f"Датасет · {format_number(n_total)} карточки. Обучение · {format_number(n_fit)} карточек.")
        st.write("Сохранённые результаты финальной оценки на test A")
        st.markdown(
            f"- **Цена** · MAPE {format_number(rp['test_mape_pct'], 2)}%, "
            f"MAE {format_number(rp['test_mae_rub'], 2)} ₽\n"
            f"- **Популярность** · F1-macro {format_number(cp['test_f1_macro'], 4)}, "
            f"Accuracy {format_number(cp['test_accuracy'] * 100, 2)}%"
        )
        st.caption("Снимок каталога Ozon. Число отзывов служит приближённой мерой популярности. "
                   "Оценки могут хуже переноситься на новые бренды и редкие дорогие товары.")


if __name__ == "__main__":
    main()
