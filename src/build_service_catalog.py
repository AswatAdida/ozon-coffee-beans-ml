"""Generate the Streamlit catalogue from the fixed train/validation assignment."""

import csv
import json
from pathlib import Path

from src.preprocessing import categorical_features, popularity_features

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "app_data/service_catalog.json"


def main():
    with (ROOT / "data/splits/random_split.csv").open(newline="", encoding="utf-8-sig") as file:
        assignments = list(csv.DictReader(file))
    validation = [row["sku"] for row in assignments if row["split"] == "validation"]
    allowed = {row["sku"] for row in assignments if row["split"] in ("train", "validation")}
    if len(allowed) != 4295 or len(validation) != 758:
        raise ValueError("Размеры train + validation не соответствуют разбиению A.")
    # Keep the second validation row used by the original Streamlit demo.
    demo_row = validation[1]
    categories = {key: set() for key in categorical_features if key != "segment"}
    demo = None
    seen = set()
    with (ROOT / "data/processed/coffee_beans_eda.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            sku = row["sku"]
            if sku not in allowed:
                continue
            if sku in seen:
                raise ValueError("В train + validation найден повторяющийся SKU.")
            seen.add(sku)
            for key, values in categories.items():
                if row[key]:
                    values.add(row[key])
            if sku == demo_row:
                demo = {key: row[key] or None for key in popularity_features}
    if seen != allowed or demo is None:
        raise ValueError("В каталоге отсутствуют карточки train + validation.")
    payload = {
        "categories": {key: sorted(values, key=lambda value: (value.casefold(), value))
                       for key, values in categories.items()},
        "demo": demo,
    }
    CATALOG.parent.mkdir(exist_ok=True)
    CATALOG.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
