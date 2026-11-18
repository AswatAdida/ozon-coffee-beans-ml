
import re
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT = PROJECT_ROOT / "data" / "processed" / "coffee_beans_clean.csv"
OUTPUT = PROJECT_ROOT / "brand_candidates.csv"


def normalize(text):
    text = str(text).casefold()
    text = text.replace("ё", "е")

    # Подчёркивания и остальные разделители заменяем пробелами
    text = re.sub(r"[\W_]+", " ", text)

    return " ".join(text.split())

def contains_brand(name, brand):
    """Ищет бренд как последовательность целых слов."""
    name_norm = normalize(name)
    brand_norm = normalize(brand)

    if not brand_norm:
        return False

    pattern = (
        r"(?<!\w)"
        + re.escape(brand_norm)
        + r"(?!\w)"
    )
    return re.search(pattern, name_norm) is not None

def find_alias_brands(name):
    """Возвращает бренды, найденные по словарю вариантов."""
    found = set()

    for brand, aliases in BRAND_ALIASES.items():
        for alias in aliases:
            if contains_brand(name, alias):
                found.add(brand)
                break

    return sorted(found)


df = pd.read_csv(INPUT)
# Исправления, проверенные вручную
MANUAL_BRANDS = {
    3559975413: "Lavazza",
    3822119200: "Lavazza",
    3974921045: "Lavazza",
    3987684348: "Lavazza",
    4331142978: "Lavazza",
    4340814579: "Lavazza",
    4355963010: "Lavazza",
    4355995254: "Lavazza",
    1638247466: "BELLO COFFEE",
    1638271585: "BELLO COFFEE",
    3185571983: "Movenpick",
    3215428421: "Movenpick",
    3220441177: "Movenpick",
    3358871730: "Movenpick",
    3544074585: "Movenpick",
    # Проверены вручную по названиям карточек
    3670494740: "BroCaffee",
    5017306050: "Lavazza",
    2328244507: "Lavazza",
    4739836240: "Lavazza",
    4519451037: "Lavazza",
    4715966200: "Lavazza",
    3567240235: "Kurukahveci Mehmet Efendi",
    4141561808: "Kimbo",
    4415035800: "EGOISTE",
    5020377932: "EGOISTE",
    5009666534: "EGOISTE",
    5404658459: "Lofbergs",
    4341119756: "Paulig",
    4811974709: "Orico",
    3559975413: "Lavazza",
    3822119200: "Lavazza",
    3974921045: "Lavazza",
    3987684348: "Lavazza",
    4331142978: "Lavazza",
    4340814579: "Lavazza",
    4355963010: "Lavazza",
    4355995254: "Lavazza",
    1638247466: "BELLO COFFEE",
    1638271585: "BELLO COFFEE",
    3185571983: "Movenpick",
    3215428421: "Movenpick",
    3220441177: "Movenpick",
    3358871730: "Movenpick",
    3544074585: "Movenpick",
}

# Проверенные альтернативные названия и линейки
BRAND_ALIASES = {
    "Lavazza": [
        "lavazza",
        "lav azza",
        "lav az",
        "lav aza",
        "qualita oro",
        "qualita rossa",
        "qualita mountain grown",
    ],
    "Bushido": [
        "bushido",
        "bushiido",
        "bushi",
        "bus hi",
        "bush",
        "red katana",
        "black katana",
        "katana",
        "katan",
        "sensei",
        "sens",
    ],
    "EGOISTE": [
        "egoiste",
        "egois",
        "ego is",
        "ego",
        "ego espresso",
        "ego espres so",
        "ego noir",
        "truffle ego",
    ],
    "BroCaffee": [
        "brocaffee",
    ],
    "Orico": [
        "orico",
    ],
    "Eilles Kaffee": [
        "eilles",
        "eilles kaffee",
    ],
    "Julius Meinl": [
        "julius meinl",
        "meinl",
    ],
    "Kimbo": [
        "kimbo",
        "кимбо",
    ],
    "Paulig": [
        "paulig",
        "паулиг",
        "паулинг",
    ],
    "Lofbergs": [
        "lofbergs",
        "löfbergs",
        "лёфбергс",
    ],
    "Kurukahveci Mehmet Efendi": [
        "kurukahveci mehmet efendi",
        "mehmet efendi",
    ],
}

brands = (
    df["brand"]
    .dropna()
    .astype(str)
    .str.strip()
)

brands = sorted(
    set(brands[brands != ""]),
    key=lambda x: (-len(normalize(x)), x.casefold())
)

missing = df[df["brand"].isna()].copy()

results = []

for _, row in missing.iterrows():
    name = row["name"]

    sku = int(row["sku"])

    if sku in MANUAL_BRANDS:
        results.append({
            "sku": sku,
            "name": name,
            "n_matches": 1,
            "brand_candidates": MANUAL_BRANDS[sku],
        })
        continue

    matches = [
        brand
        for brand in brands
        if contains_brand(name, brand)
    ]
    alias_matches = find_alias_brands(name)

    matches.extend(alias_matches)

    # Убираем варианты, отличающиеся только регистром.
    unique_matches = {}
    for brand in matches:
        unique_matches.setdefault(normalize(brand), brand)

    matches = list(unique_matches.values())

    results.append({
        "sku": row["sku"],
        "name": name,
        "n_matches": len(matches),
        "brand_candidates": " | ".join(matches),
    })

result = pd.DataFrame(results)

result.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("Всего карточек без бренда:", len(result))

print("\nКоличество найденных кандидатов:")
print(result["n_matches"].value_counts().sort_index())

print("\nПримеры однозначных совпадений:")
print(
    result[result["n_matches"] == 1][
        ["sku", "name", "brand_candidates"]
    ].head(20).to_string(index=False)
)

print("\nПримеры неоднозначных совпадений:")
print(
    result[result["n_matches"] > 1][
        ["sku", "name", "brand_candidates"]
    ].head(20).to_string(index=False)
)

print(f"\nРезультаты сохранены в {OUTPUT}")
