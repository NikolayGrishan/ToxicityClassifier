import unittest
from unittest.mock import patch

from src.ml import predict_v9


class PredictionTests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(predict_v9._decision(.4, .4),
                         {"label": 1, "is_toxic": True, "probability": .4})
        self.assertFalse(predict_v9._decision(.39999, .4)["is_toxic"])
        with self.assertRaises(ValueError):
            predict_v9._decision(float("nan"), .4)

    def test_invalid_inputs_before_loading(self):
        with patch.object(predict_v9, "_load") as load:
            self.assertEqual(predict_v9.predict_many([]), [])
            for invalid in ("текст", ["ответ", "  "], [None], None):
                with self.assertRaises(ValueError):
                    predict_v9.predict_many(invalid)
            load.assert_not_called()
