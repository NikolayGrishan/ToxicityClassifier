"""Дообучение RuBERT-tiny2 и RuBERT-base из локального каталога весов."""

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data_loader import DATA_DIR, load_training_data

MAX_LENGTH = 192
BATCH_SIZE = 32
THRESHOLD = 0.4


def encode(tokenizer, texts, device):
    return tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH,
                     padding="max_length", return_tensors="pt").input_ids.to(device)


def inputs(tokens, pad_id):
    return dict(input_ids=tokens, attention_mask=tokens.ne(pad_id).long())


@torch.inference_mode()
def evaluate(model, tokens, labels, pad_id):
    model.eval()
    probabilities = torch.cat([
        model(**inputs(batch, pad_id)).logits.softmax(1)[:, 1]
        for batch in tokens.split(BATCH_SIZE)
    ])
    pred = probabilities >= THRESHOLD
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    tp = int((pred & (labels == 1)).sum())
    return dict(f1=2 * tp / max(1, 2 * tp + fp + fn), fp=fp, fn=fn)


def train(pretrained, output, data=DATA_DIR, epochs=3, seed=42):
    if epochs < 1:
        raise ValueError("Нужна хотя бы одна эпоха")
    source = Path(pretrained).resolve(strict=True)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Для сохранения модели нужен пустой каталог")
    training, validation = load_training_data(data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, num_labels=2, weights_only=True
    ).to(device)
    model.config.id2label = {0: "neutral", 1: "toxic"}
    model.config.label2id = {"neutral": 0, "toxic": 1}
    model.config.threshold = THRESHOLD
    model.config.max_input_tokens = MAX_LENGTH
    x = encode(tokenizer, training.text, device)
    y = torch.tensor(training.toxic.tolist(), dtype=torch.long, device=device)
    valid = encode(tokenizer, validation.text, device)
    labels = torch.tensor(validation.toxic.tolist(), dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=cuda)
    steps = epochs * ((len(y) + BATCH_SIZE - 1) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), device=device).split(BATCH_SIZE)
        for ids in order:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=cuda and torch.cuda.is_bf16_supported()):
                loss = model(**inputs(x[ids], tokenizer.pad_token_id), labels=y[ids]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        metrics = evaluate(model, valid, labels, tokenizer.pad_token_id)
        history.append(dict(epoch=epoch, **metrics))
        print(history[-1], flush=True)
        if metrics["f1"] > best:
            best = metrics["f1"]
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)
        (output / "training.json").write_text(json.dumps(history, indent=2), encoding="utf8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    train(**vars(parser.parse_args()))
