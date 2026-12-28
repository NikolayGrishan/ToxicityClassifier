from typing import TypedDict


class Prediction(TypedDict):
    label: int
    is_toxic: bool
    probability: float


def predict(text: str) -> Prediction:
    """Вернуть класс и вероятность именно токсичного класса от 0 до 1."""
    if not text.strip():
        raise ValueError("Введите комментарий.")
    raise NotImplementedError("Модель ещё не подключена.")
