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

from .address_pairs import generate_pairs
from .data_loader import DATA_DIR, load_training_data

MAX_LENGTH = 192
BATCH_SIZE = 32
THRESHOLD = 0.4


def encode(tokenizer, texts, device, lowercase=False):
    prepared = [text.lower() if lowercase else text for text in texts]
    return tokenizer(prepared, truncation=True, max_length=MAX_LENGTH,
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


def train(pretrained, output, data=DATA_DIR, epochs=3, seed=42, paired=False, lowercase=False):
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
    model.config.case_mode = "lower" if lowercase else "original"
    x = encode(tokenizer, training.text, device, lowercase)
    y = torch.tensor(training.toxic.tolist(), dtype=torch.long, device=device)
    valid = encode(tokenizer, validation.text, device, lowercase)
    labels = torch.tensor(validation.toxic.tolist(), dtype=torch.long, device=device)
    if paired:
        pairs = generate_pairs([*training.text, *validation.text])
        if not pairs:
            raise ValueError("Нет независимых пар для обучения")
        pair_x = encode(tokenizer, [t for a, b, _ in pairs for t in (a, b)], device, lowercase)
        pair_y = torch.tensor([label for _, _, label in pairs], device=device).repeat_interleave(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=cuda)
    steps = epochs * ((len(y) + BATCH_SIZE - 1) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), device=device).split(BATCH_SIZE)
        if paired:
            chunks = torch.tensor_split(torch.randperm(len(pairs), device=device), len(order))
        for i, ids in enumerate(order):
            optimizer.zero_grad(set_to_none=True)
            tokens, targets = x[ids], y[ids]
            if paired and len(chunks[i]):
                first = 2 * chunks[i]
                indices = torch.stack((first, first + 1), dim=1).flatten()
                tokens = torch.cat((tokens, pair_x[indices]))
                targets = torch.cat((targets, pair_y[indices]))
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=cuda and torch.cuda.is_bf16_supported()):
                result = model(**inputs(tokens, tokenizer.pad_token_id), labels=targets)
                loss = result.loss
                if len(tokens) > len(ids):
                    # Штраф за изменение вероятности при добавлении местоимения.
                    probs = result.logits[len(ids):].float().softmax(1)[:, 1].view(-1, 2)
                    loss = loss + 2 * (probs[:, 0] - probs[:, 1]).square().sum() / len(targets)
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
    parser.add_argument("--paired", action="store_true", help="Добавить пары с местоимениями")
    parser.add_argument("--lowercase", action="store_true", help="Переводить текст в нижний регистр")
    train(**vars(parser.parse_args()))
