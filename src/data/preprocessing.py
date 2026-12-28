
import pandas as pd


def make_comparison_key(text: str) -> str:
    """
    Создаёт упрощённый ключ для сравнения комментариев.
    Игнорирует регистр и лишние пробелы.
    """
    return " ".join(text.casefold().split())


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Очищает датасет от пустых комментариев,
    повторов и противоречивых меток.

    Возвращает очищенную таблицу и статистику.
    """

    # 1. Проверяем наличие необходимых столбцов
    required_columns = {"comment", "toxic"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "В таблице отсутствуют необходимые столбцы: comment и toxic"
        )

    # Создаём копию исходной таблицы
    df = df.copy()

    stats = {
        "Исходное количество строк": len(df)
    }

    # 2. Подготавливаем текст комментариев
    df["comment"] = df["comment"].fillna("").astype(str).str.strip()

    # 3. Проверяем метки классов
    df["toxic"] = pd.to_numeric(df["toxic"], errors="coerce")

    invalid_mask = ~df["toxic"].isin([0, 1])

    stats["Удалено строк с некорректными метками"] = int(
        invalid_mask.sum()
    )

    df = df.loc[~invalid_mask].copy()

    df["toxic"] = df["toxic"].astype(int)

    # 4. Удаляем пустые комментарии
    empty_mask = df["comment"].eq("")

    stats["Удалено пустых текстов"] = int(empty_mask.sum())

    df = df.loc[~empty_mask].copy()

    # 5. Создаём ключи для сравнения комментариев
    df["_comparison_key"] = df["comment"].apply(make_comparison_key)

    # 6. Находим комментарии с разными метками
    label_counts = df.groupby("_comparison_key")["toxic"].nunique()

    conflicting_keys = label_counts[label_counts > 1].index

    conflicting_mask = df["_comparison_key"].isin(conflicting_keys)

    stats["Спорных групп с разными метками"] = len(conflicting_keys)
    stats["Удалено строк со спорными метками"] = int(conflicting_mask.sum())

    df = df.loc[~conflicting_mask].copy()

    # 7. Удаляем повторяющиеся комментарии
    duplicate_mask = df.duplicated(
        subset="_comparison_key",
        keep="first"
    )

    stats["Удалено повторов"] = int(duplicate_mask.sum())

    df = df.loc[~duplicate_mask].copy()

 # 8. Удаляем вспомогательный столбец
    df = df.drop(columns=["_comparison_key"])

    # 9. Переименовываем столбец comment в text
    df = df.rename(columns={"comment": "text"})

    # 10. Сбрасываем индексы
    df = df.reset_index(drop=True)

    # 11. Сохраняем итоговую статистику
    stats["Итоговое количество строк"] = len(df)
    stats["Всего удалено строк"] = (
        stats["Исходное количество строк"] - len(df)
    )

    return df, stats