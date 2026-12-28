import os
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import joblib


class Prediction(TypedDict):
    label: int
    is_toxic: bool
    probability: float


@lru_cache(maxsize=1)
def _load(path: Path):
    if not path.is_file():
        raise FileNotFoundError("Модель не найдена. Проверьте путь к classifier.joblib.")
    return joblib.load(path)


def predict(text: str) -> Prediction:
    """Вернуть класс и вероятность именно токсичного класса от 0 до 1."""
    if not text.strip():
        raise ValueError("Введите комментарий.")
    default = Path(__file__).resolve().parents[2] / "models" / "classifier.joblib"
    bundle = _load(Path(os.getenv("TOXIC_MODEL", default)))
    probability = float(bundle["pipeline"].predict_proba([text])[0, 1])
    toxic = probability >= bundle["threshold"]
    return {"label": int(toxic), "is_toxic": toxic, "probability": probability}
