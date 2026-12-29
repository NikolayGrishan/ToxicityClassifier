"""Загрузка подготовленных комментариев без изменения исходного текста."""

import csv
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


def load_split(path: str | Path) -> pd.DataFrame:
    """Прочитать одну выборку и проверить схему, метки и дубликаты."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла выборки: {path}")

    rows = []
    seen = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != ["text", "toxic"]:
                raise ValueError(f"{path.name}: ожидается заголовок text,toxic")

            for row in reader:
                location = f"{path.name}, строка {reader.line_num}"
                if len(row) != 2:
                    raise ValueError(f"{location}: ожидаются ровно два поля")
                text, label = row
                key = _text_key(text)
                if not key:
                    raise ValueError(f"{location}: пустой комментарий")
                if label not in ("0", "1"):
                    raise ValueError(f"{location}: toxic должен быть 0 или 1")
                if key in seen:
                    raise ValueError(f"{location}: повтор комментария")
                seen.add(key)
                rows.append((text, int(label)))
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: ожидается кодировка UTF-8") from error
    except csv.Error as error:
        raise ValueError(f"{path.name}: ошибка CSV в строке {reader.line_num}") from error

    if not rows:
        raise ValueError(f"{path.name}: нет комментариев")
    frame = pd.DataFrame(rows, columns=["text", "toxic"])
    if frame["toxic"].nunique() != 2:
        raise ValueError(f"{path.name}: нужны оба класса (0 и 1)")
    return frame


def _text_key(text: str) -> str:
    """Игнорировать регистр и различия в пробелах только при поиске повторов."""
    return " ".join(text.casefold().split())


def load_training_data(directory: str | Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить обучение и валидацию, не открывая тестовую выборку."""
    directory = Path(directory)
    train = load_split(directory / "train.csv")
    validation = load_split(directory / "validation.csv")
    train_keys = set(train["text"].map(_text_key))
    overlap = validation["text"].map(_text_key).isin(train_keys).sum()
    if overlap:
        raise ValueError(f"train.csv и validation.csv: общих комментариев — {overlap}")
    return train, validation


if __name__ == "__main__":
    try:
        train, validation = load_training_data()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    for name, frame in (("train", train), ("validation", validation)):
        print(f"{name}: строк {len(frame)}, токсичных {frame['toxic'].sum()}")
