import unittest

from src.ml.predict import predict


class InputTests(unittest.TestCase):
    def test_blank_comment(self):
        for text in ("", "  ", "\n\t"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                predict(text)
