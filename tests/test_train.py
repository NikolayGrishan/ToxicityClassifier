import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import pandas as pd

from src.ml.predict import predict
from src.ml.train import train_models


class TrainingTests(unittest.TestCase):
    def test_training_and_prediction(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.csv").write_text(
                "text,toxic\nСпасибо друг,0\nСпасибо отлично,0\nТы хам,1\nГрубиян,1", encoding="utf8")
            (root / "validation.csv").write_text(
                "text,toxic\nСпасибо уникально,0\nПросто хам уникально,1", encoding="utf8")
            output = root / "models"
            train_models(root, output)
            self.assertEqual(len(pd.read_csv(output / "validation_metrics.csv")), 18)
            for name in ("classifier", "baseline"):
                path = output / f"{name}.joblib"
                bundle = joblib.load(path)
                blocks = dict(bundle["pipeline"]["tfidf"].transformer_list)
                self.assertIn("спасибо", blocks["word"].vocabulary_)
                self.assertIn("спа", blocks["char"].vocabulary_)
                self.assertNotIn("уникально", blocks["word"].vocabulary_)
                self.assertNotIn("уни", blocks["char"].vocabulary_)
                with patch.dict(os.environ, TOXIC_MODEL=str(path)):
                    result = predict("Спасибо")
                self.assertEqual(result["label"], int(result["is_toxic"]))
                self.assertEqual(result["is_toxic"], result["probability"] >= bundle["threshold"])
