"""Integration checks using the existing final artifacts and Streamlit AppTest."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from app import CATALOG, catalog_options, format_number
from src.inference import (
    MODEL_DIR, PRICE_ARTIFACT, PROBABILITY_COLUMNS,
    load_popularity_model, load_price_model, predict_popularity, predict_price,
)


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def app_with_unspecified_roast_example():
    from unittest.mock import patch
    from app import CATALOG, catalog_options, main

    options, demo = catalog_options(CATALOG)
    demo = {**demo, "roast_group": "Не указана"}
    with patch("app.catalog_options", return_value=(options, demo)):
        main()


class StreamlitAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=25)
        self.app.run()
        self.assertFalse(self.app.exception)

    def submit(self):
        button(self.app, "Получить оценку").click().run()
        self.assertFalse(self.app.exception)

    def test_demo_matches_direct_prediction_and_resubmits(self):
        button(self.app, "Заполнить пример").click().run()
        self.submit()

        card = json.loads(CATALOG.read_text(encoding="utf-8"))["demo"]
        forest, catboost = load_price_model(), load_popularity_model()
        expected_price = predict_price(forest, card).iloc[0]
        expected_popularity = predict_popularity(catboost, card).iloc[0]
        actual_price, actual_popularity = self.app.session_state["prediction"]
        self.assertAlmostEqual(actual_price, expected_price, places=9)
        self.assertEqual(self.app.metric[0].value, f"{format_number(expected_price, 2)} ₽")
        self.assertEqual(actual_popularity["popularity_class"], expected_popularity["popularity_class"])
        np.testing.assert_allclose([actual_popularity[column] for column in PROBABILITY_COLUMNS],
                                   expected_popularity[PROBABILITY_COLUMNS], rtol=0, atol=1e-12)
        bars = self.app.get("progress")
        self.assertEqual(len(bars), 4)
        for bar, probability in zip(bars, expected_popularity[PROBABILITY_COLUMNS]):
            self.assertIn(f"{format_number(probability * 100, 2)}%", bar.proto.text)

        self.app.text_input(key="price").set_value("999,50")
        self.app.text_input(key="weight_g_actual").set_value("250")
        self.submit()
        updated_price, updated_popularity = self.app.session_state["prediction"]
        self.assertNotEqual(updated_price, actual_price)
        self.assertNotEqual(updated_popularity, actual_popularity)
        card.update(price=999.50, weight_g_actual=250)
        self.assertAlmostEqual(updated_price, predict_price(forest, card).iloc[0], places=9)
        np.testing.assert_allclose([updated_popularity[column] for column in PROBABILITY_COLUMNS],
                                   predict_popularity(catboost, card).iloc[0][PROBABILITY_COLUMNS],
                                   rtol=0, atol=1e-12)

    def test_optional_inputs_unknown_brand_and_reset(self):
        self.app.text_input(key="custom_brand").set_value("__Бренд вне обучающего каталога__")
        self.submit()
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.metric), 1)
        self.assertIn("Укажите известную цену", self.app.info[0].value)
        self.app.text_input(key="price").set_value("1800")
        self.submit()
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.metric), 2)
        self.assertEqual(len(self.app.get("progress")), 4)
        button(self.app, "Сбросить форму").click().run()
        self.assertEqual(self.app.text_input(key="price").value, "")
        self.assertEqual(self.app.text_input(key="custom_brand").value, "")
        self.assertEqual(len(self.app.metric), 0)

    def test_invalid_values_do_not_show_predictions(self):
        for key, value in {
            "weight_g_actual": "0", "units_in_pack": "1.5", "arabica_percent": "101",
            "price": "−50 ₽", "min_temperature": "25", "max_temperature": "15",
        }.items():
            self.app.text_input(key=key).set_value(value)
        self.submit()
        self.assertEqual(len(self.app.error), 5)
        self.assertTrue(any("Известная цена" in error.value for error in self.app.error))
        self.assertFalse(self.app.metric)

        self.app.text_input(key="price").set_value("-50")
        self.submit()
        self.assertTrue(any("Известная цена" in error.value and "больше нуля" in error.value
                            for error in self.app.error))

    def test_missing_model_has_restore_instructions(self):
        is_file = Path.is_file

        def pretend_missing(path):
            return path != MODEL_DIR / PRICE_ARTIFACT and is_file(path)

        with patch.object(Path, "is_file", pretend_missing):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn(PRICE_ARTIFACT, self.app.error[0].value)
        self.assertIn("src.train_final_models", self.app.code[0].value)

    def test_roast_placeholder_preserves_loaded_category_only(self):
        app = AppTest.from_function(app_with_unspecified_roast_example, default_timeout=25).run()
        roast = app.selectbox(key="roast_group")
        self.assertEqual(roast.options.count("Не указана"), 1)
        self.assertNotIn("Не указано", roast.options)
        self.assertIn("Без обжарки", roast.options)
        self.assertEqual(roast.value, "Не указана")
        with patch("app.predict_price", wraps=predict_price) as price, patch(
            "app.predict_popularity", wraps=predict_popularity,
        ) as popularity:
            button(app, "Заполнить пример").click().run()
            self.assertEqual(app.selectbox(key="roast_group").value, "Не указана")
            button(app, "Получить оценку").click().run()
            for prediction in (price, popularity):
                self.assertEqual(prediction.call_args.args[1]["roast_group"], "Не указана")

            _, demo = catalog_options(CATALOG)
            card = {**demo, "roast_group": "Не указана"}
            actual_price, actual_popularity = app.session_state["prediction"]
            self.assertAlmostEqual(actual_price, predict_price(price.call_args.args[0], card).iloc[0], places=9)
            expected_popularity = predict_popularity(popularity.call_args.args[0], card).iloc[0]
            np.testing.assert_allclose([actual_popularity[key] for key in PROBABILITY_COLUMNS],
                                       expected_popularity[PROBABILITY_COLUMNS], rtol=0, atol=1e-12)
            self.assertEqual(actual_popularity["popularity_class"], expected_popularity["popularity_class"])

            for selection, expected in [("Без обжарки", "Без обжарки"), ("Не указана", None)]:
                app.selectbox(key="roast_group").select(selection)
                button(app, "Получить оценку").click().run()
                self.assertFalse(app.exception)
                for prediction in (price, popularity):
                    self.assertEqual(prediction.call_args.args[1]["roast_group"], expected)


if __name__ == "__main__":
    unittest.main()
