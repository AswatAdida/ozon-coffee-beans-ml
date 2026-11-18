
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/coffee_beans_clean.csv"
CANDIDATES = ROOT / "brand_candidates.csv"
OUTPUT = ROOT / "data/processed/coffee_beans_brands_recovered.csv"

df = pd.read_csv(INPUT)
candidates = pd.read_csv(CANDIDATES)

# Ручные исправления, согласованные при проверке.
manual_skus = {
    3559975413, 3822119200, 3974921045,
    3987684348, 4331142978, 4340814579,
    4355963010, 4355995254,
    1638247466, 1638271585,
    3185571983, 3215428421, 3220441177,
    3358871730, 3544074585,
    3670494740, 5017306050,
    2328244507, 4739836240, 4519451037,
    4715966200, 3567240235, 4141561808,
    4415035800, 5020377932, 5009666534,
    5404658459, 4341119756, 4811974709,
}

# Отмечаем происхождение бренда.
df["brand_source"] = "missing"
df.loc[df["brand"].notna(), "brand_source"] = "original"

# Берём только однозначные совпадения.
found = candidates[candidates["n_matches"] == 1].copy()

# Проверяем, что у каждого SKU один результат.
assert found["sku"].is_unique

brand_map = found.set_index("sku")["brand_candidates"]

mask = df["brand"].isna() & df["sku"].isin(brand_map.index)

df.loc[mask, "brand"] = df.loc[mask, "sku"].map(brand_map)

df.loc[mask, "brand_source"] = "matched"

manual_mask = mask & df["sku"].isin(manual_skus)
df.loc[manual_mask, "brand_source"] = "manual"

# Контроль качества.
assert len(df) == 5059
assert df["sku"].is_unique
assert df["brand"].isna().sum() == (
    (candidates["n_matches"] == 0).sum()
)

df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("Размер датасета:", df.shape)
print("\nИсточники брендов:")
print(df["brand_source"].value_counts())

print("\nОсталось пропусков бренда:", df["brand"].isna().sum())
print("Доля пропусков: {:.2f}%".format(
    df["brand"].isna().mean() * 100
))
print("\nСохранено:", OUTPUT)
