from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "open_meteo_daily_20261222_170849_931228Z.csv"
OUTPUT = ROOT / "data" / "processed"

FIELDS = ["city", "date", "max_temp_c"]
KEY = ["city", "date"]
CITIES = {"Санкт-Петербург", "Москва", "Казань"}


def log_step(journal, field, rule, before, after, reason, possible_loss):
    journal.append({
        "field": field,
        "rule": rule,
        "rows_before": before,
        "rows_after": after,
        "reason": reason,
        "possible_loss": possible_loss,
    })


def convert_types(df, journal):
    clean = df.copy()
    clean["city"] = clean["city"].str.strip().replace("", pd.NA)
    clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="raise")
    clean["max_temp_c"] = pd.to_numeric(clean["max_temp_c"], errors="raise")
    log_step(
        journal, "city, date, max_temp_c", "Приведение типов", len(df), len(clean),
        "Название города очищено от пробелов, дата и температура приведены к нужным типам.",
        "Строки сохранены. Ошибка преобразования останавливает запуск.",
    )
    return clean


def remove_exact_duplicates(df, journal):
    clean = df.drop_duplicates().copy()
    log_step(
        journal, "Все поля", "Удаление полных повторов", len(df), len(clean),
        "Одинаковые записи об одном дне учитываются один раз.",
        "Удаляются только полные копии.",
    )
    return clean


def validate(df, journal):
    missing = df[FIELDS].isna().sum()
    print("Пропуски после преобразования типов и удаления полных повторов:")
    print(missing.to_string())

    assert not df.empty, "Таблица пуста."
    assert missing.sum() == 0, "Есть пропуски в критических полях."
    assert not df.duplicated(KEY).any(), "Есть конфликтующие записи по городу и дате."
    assert set(df["city"]) == CITIES, "Набор городов отличается от ожидаемого."
    assert df["max_temp_c"].between(-90, 60).all(), (
        "Температура вне широкого контрольного диапазона от −90 до +60 °C."
    )

    summer_days = pd.date_range("2024-06-01", "2024-08-31").append(
        pd.date_range("2025-06-01", "2025-08-31")
    )
    expected_keys = set((city, date) for city in CITIES for date in summer_days)
    actual_keys = set(df[KEY].itertuples(index=False, name=None))
    assert actual_keys == expected_keys, "Есть пропущенные или лишние дни."

    log_step(
        journal, "city, date, max_temp_c", "Проверка качества", len(df), len(df),
        "Проверены пропуски, уникальность ключа, города, диапазон и полнота дат.",
        "При нарушении проверок скрипт останавливается до записи результата.",
    )
    return df


def inspect_outliers(df, journal):
    temperatures = df.groupby(["city", df["date"].dt.year])["max_temp_c"]
    q1 = temperatures.transform("quantile", q=0.25)
    q3 = temperatures.transform("quantile", q=0.75)
    iqr = q3 - q1
    unusual = (df["max_temp_c"] < q1 - 1.5 * iqr) | (
        df["max_temp_c"] > q3 + 1.5 * iqr
    )

    count = int(unusual.sum())
    print(f"Редких значений по правилу IQR: {count}")
    if count:
        print(df.loc[unusual, FIELDS].to_string(index=False))

    log_step(
        journal, "max_temp_c", f"Диагностика IQR: {count} значений", len(df), len(df),
        "Температуры сравнены внутри каждого города и летнего сезона.",
        "Редкие значения сохранены: они могут быть реальными и влиять на длину серии.",
    )
    return df


def main():
    raw = pd.read_csv(INPUT, dtype="string")[FIELDS]
    print(f"Полных повторов в исходном CSV: {raw.duplicated().sum()}")
    journal = []

    clean = (
        raw.pipe(convert_types, journal)
        .pipe(remove_exact_duplicates, journal)
        .pipe(validate, journal)
        .pipe(inspect_outliers, journal)
        .sort_values(KEY)
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUTPUT / "open_meteo_clean.csv", index=False, date_format="%Y-%m-%d")
    pd.DataFrame(journal).to_csv(
        OUTPUT / "cleaning_journal.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Проверки пройдены. Строк до и после очистки: {len(raw)} → {len(clean)}.")


if __name__ == "__main__":
    main()