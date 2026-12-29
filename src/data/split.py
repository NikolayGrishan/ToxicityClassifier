
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data.preprocessing import clean_dataset


def split_dataset():
    """
    Очищает исходный датасет и разделяет его
    на обучающую, проверочную и тестовую выборки.
    """

    # 1. Определяем пути к файлам
    project_root = Path(__file__).resolve().parents[2]

    raw_path = project_root / "data" / "raw" / "labeled.csv"
    output_dir = project_root / "data" / "processed"

    # Создаём папку для обработанных данных
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Загружаем исходную таблицу
    df = pd.read_csv(raw_path, keep_default_na=False)

    # 3. Очищаем данные
    df, stats = clean_dataset(df)

    print("Статистика очистки:")
    print(stats)

    # 4. Отделяем 70% данных для обучения
    train, temporary = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["toxic"]
    )

    # 5. Делим оставшиеся 30% поровну
    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=42,
        stratify=temporary["toxic"]
    )

    # 6. Сохраняем выборки в CSV
    train.to_csv(output_dir / "train.csv", index=False, encoding="utf-8")
    validation.to_csv(output_dir / "validation.csv", index=False, encoding="utf-8")
    test.to_csv(output_dir / "test.csv", index=False, encoding="utf-8")

    # 7. Выводим размеры выборок
    print("\nРазмеры выборок:")
    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

    print("\nРаспределение классов:")

    for name, dataset in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        print(f"\n{name}:")
        print(dataset["toxic"].value_counts().sort_index())

    print("\nВсе три выборки успешно сохранены!")

if __name__ == "__main__":
    split_dataset()
