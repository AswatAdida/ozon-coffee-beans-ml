
from pathlib import Path
from collections import Counter, defaultdict
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

candidates = pd.read_csv(ROOT / "brand_candidates.csv")

# SKU, для которых бренд уже проверен вручную.
# Включаем все ранее согласованные исправления.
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

# Берём только карточки без найденного бренда,
# исключая вручную проверенные SKU.
missing = candidates[
    (candidates["n_matches"] == 0)
    & (~candidates["sku"].isin(manual_skus))
].copy()

word_counts = Counter()
word_examples = defaultdict(list)

for _, row in missing.iterrows():
    name = str(row["name"])
    sku = int(row["sku"])

    # Последовательности латинских букв.
    words = re.findall(r"[A-Za-z]+", name)

    # Считаем присутствие слова в карточке.
    unique_words = set(word.lower() for word in words)

    for word in unique_words:
        if len(word) < 3:
            continue

        word_counts[word] += 1

        if len(word_examples[word]) < 3:
            word_examples[word].append(
                f"{sku}: {name}"
            )

rows = []

for word, count in word_counts.most_common():
    rows.append({
        "word": word,
        "cards_count": count,
        "examples": " || ".join(word_examples[word]),
    })

result = pd.DataFrame(rows)

output = ROOT / "english_words_candidates.csv"
result.to_csv(output, index=False, encoding="utf-8-sig")

print("Карточек для анализа:", len(missing))
print("Уникальных английских слов:", len(result))

print("\n100 самых частых слов:\n")
print(
    result[["word", "cards_count"]]
    .head(100)
    .to_string(index=False)
)

print(f"\nПолный список сохранён: {output}")
