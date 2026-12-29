"""Проверка локального классификатора на CPU до калибровки."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .train_rubert import MAX_LENGTH, encode, inputs


@torch.inference_mode()
def check_cpu(directory, texts):
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True
    ).cpu().eval()
    config = model.config
    mode = getattr(config, "case_mode", "original")
    if mode not in ("lower", "original") or config.max_input_tokens != MAX_LENGTH:
        raise ValueError("Неподдерживаемые параметры обработки текста")
    tokens = encode(tokenizer, texts, "cpu", lowercase=mode == "lower")
    probabilities = model(**inputs(tokens, tokenizer.pad_token_id)).logits.softmax(1)[:, 1]
    if not torch.isfinite(probabilities).all():
        raise ValueError("Получены некорректные вероятности")
    return probabilities.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    examples = ["Ты молодец", "ТЫ МОЛОДЕЦ", "ты молодец", "Ты идиот", "ТЫ ИДИОТ"]
    for text, probability in zip(examples, check_cpu(args.directory, examples)):
        print(f"{text} — {probability:.2%}")
