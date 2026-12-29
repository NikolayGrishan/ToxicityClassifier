"""Обучение двух классификаторов и выбор порога на валидационной выборке."""

import argparse
from pathlib import Path

import joblib
from sklearn.base import clone
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from .data_loader import DATA_DIR, load_training_data


def combined_tfidf(max_ngram):
    """Объединить словесные и внутрисловные признаки с равным весом."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, max_ngram))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
    ])


def candidates():
    for alpha in (0.1, 0.5, 1.0):
        yield "baseline", f"alpha={alpha}", MultinomialNB(alpha=alpha)
    for c in (0.1, 1.0, 10.0):
        for weight in (None, "balanced"):
            yield "classifier", f"C={c}, weight={weight}", LogisticRegression(
                alpha=1 / c, class_weight=weight, max_iter=500, random_state=42
            )


def scores(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0
    )
    return dict(threshold=threshold, accuracy=accuracy_score(labels, predicted),
                precision=precision, recall=recall, f1=f1)


REGULARIZATION_GRID = (
    .001, .003, .01, .03, .05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3,
    4, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 200, 300, 500, 1000,
)


def refine_classifier(pipeline, train, valid, threshold, output):
    """При выбранном пороге уточнить C без повторного обучения словаря."""
    features = pipeline["tfidf"]
    x_train = features.transform(train.text)
    x_valid = features.transform(valid.text)
    rows = []
    best_rank = None
    with threadpool_limits(limits=1, user_api="blas"):
        for c in REGULARIZATION_GRID:
            model = clone(pipeline["model"]).set_params(alpha=1 / c)
            model.fit(x_train, train.toxic)
            row = scores(valid.toxic, model.predict_proba(x_valid)[:, 1], threshold)
            rows.append(dict(C=c, **row))
            rank = (row["f1"], row["recall"], -c)
            if best_rank is None or rank > best_rank:
                best_rank, winner = rank, model
    pd.DataFrame(rows).to_csv(output / "regularization.csv", index=False)
    return pipeline.set_params(model=winner)


def train_models(directory, output):
    train, valid = load_training_data(directory)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results, best = [], {}
    for n in (1, 2):
        # Одинаковые признаки для всех кандидатов внутри одной серии.
        vectorizer = combined_tfidf(n)
        x_train = vectorizer.fit_transform(train.text)
        x_valid = vectorizer.transform(valid.text)
        for name, params, model in candidates():
            with threadpool_limits(limits=1, user_api="blas"):
                model.fit(x_train, train.toxic)
            probabilities = model.predict_proba(x_valid)[:, 1]
            row = dict(model=name, max_ngram=n, params=params,
                       **scores(valid.toxic, probabilities, 0.5))
            results.append(row)
            rank = (row["f1"], row["recall"])
            if name not in best or rank > best[name][0]:
                pipeline = Pipeline([("tfidf", vectorizer), ("model", model)])
                best[name] = rank, row, probabilities, pipeline

    thresholds = []
    for name, (_, row, probabilities, pipeline) in best.items():
        trials = [{**row, **scores(valid.toxic, probabilities, t / 100)}
                  for t in range(30, 71, 5)]
        thresholds.extend(trials)
        selected = max(trials, key=lambda x: (
            x["f1"], x["recall"], -abs(round(x["threshold"] * 100) - 50)
        ))
        if name == "classifier":
            pipeline = refine_classifier(pipeline, train, valid, selected["threshold"], output)
            model = pipeline["model"]
            selected.update(params=f"C={1 / model.alpha}, weight={model.class_weight}",
                            **scores(valid.toxic, pipeline.predict_proba(valid.text)[:, 1],
                                     selected["threshold"]))
        print(selected)
        joblib.dump({"pipeline": pipeline, "threshold": selected["threshold"]},
                    output / f"{name}.joblib", compress=3)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    pd.DataFrame(thresholds).to_csv(output / "thresholds.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.data.resolve() == args.output.resolve():
        parser.error("Укажите отдельную папку для результатов")
    train_models(args.data, args.output)
