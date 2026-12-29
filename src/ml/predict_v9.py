"""Local CPU inference for RuBERT 9.0."""
from functools import lru_cache
from pathlib import Path
from typing import TypedDict
import os
import math


class Prediction(TypedDict):
    label: int
    is_toxic: bool
    probability: float


def _decision(p: float, threshold: float) -> Prediction:
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Некорректная вероятность.")
    toxic = p >= threshold
    return dict(label=int(toxic), is_toxic=toxic, probability=p)


@lru_cache(maxsize=1)
def _load():
    default = Path(__file__).resolve().parents[2] / "models" / "rubert-v9"
    path = Path(os.getenv("TOXIC_V9_DIR", default))
    for file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (path / file).is_file():
            raise FileNotFoundError(f"Не найден файл модели 9.0: {path / file}")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).cpu().eval()
    cfg = model.config
    if (getattr(cfg, "release", None) != "9.0" or cfg.threshold != 0.4
            or cfg.id2label[1] != "toxic" or cfg.case_mode != "lower"):
        raise ValueError("Ожидается модель RuBERT 9.0 с порогом 40%.")
    return tokenizer, model


def predict_many(texts: list[str]) -> list[Prediction]:
    """Return one prediction per nonempty input, preserving order."""
    if not isinstance(texts, (list, tuple)) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Введите непустой комментарий.")
    if not texts:
        return []
    tokenizer, model = _load()
    import torch
    cfg = model.config
    sig = cfg.calibration
    results = []
    for i in range(0, len(texts), 32):
        batch = [t.lower() for t in texts[i:i+32]]
        x = tokenizer(batch, padding=True, truncation=True,
                      max_length=cfg.max_input_tokens, return_tensors="pt")
        with torch.inference_mode():
            raw = model(**x).logits.softmax(1)[:, 1].double()
        calibrated = torch.sigmoid(sig["slope"] * torch.logit(raw, eps=1e-12)
                                   + sig["intercept"])
        results.extend(_decision(p, cfg.threshold) for p in calibrated.tolist())
    return results


def predict(text: str) -> Prediction:
    return predict_many([text])[0]
