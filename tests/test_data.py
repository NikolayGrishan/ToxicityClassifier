import unittest
import pandas as pd

from src.data.preprocessing import clean_dataset


class TestDataCleaning(unittest.TestCase):

    def test_removes_empty_comments_and_invalid_labels(self):
        df = pd.DataFrame({
            "comment": ["Привет", "   ", "Плохой комментарий"],
            "toxic": [0, 1, 2]
        })

        cleaned, stats = clean_dataset(df)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["text"], "Привет")
        self.assertEqual(stats["Удалено пустых текстов"], 1)
        self.assertEqual(
            stats["Удалено строк с некорректными метками"], 1
        )

    def test_removes_duplicates(self):
        df = pd.DataFrame({
            "comment": ["Привет", " ПРИВЕТ ", "Другой текст"],
            "toxic": [0, 0, 1]
        })

        cleaned, stats = clean_dataset(df)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(stats["Удалено повторов"], 1)

    def test_removes_conflicting_labels(self):
        df = pd.DataFrame({
            "comment": ["Привет", " ПРИВЕТ ", "Другой текст"],
            "toxic": [0, 1, 0]
        })

        cleaned, stats = clean_dataset(df)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(
            stats["Удалено строк со спорными метками"], 2
        )

    def test_preserves_text_content(self):
        original = "  Привет   мир! 😊  "

        df = pd.DataFrame({
            "comment": [original],
            "toxic": [0]
        })

        cleaned, _ = clean_dataset(df)

        self.assertEqual(
            cleaned.iloc[0]["text"],
            "Привет   мир! 😊"
        )

    def test_output_columns(self):
        df = pd.DataFrame({
            "comment": ["Привет"],
            "toxic": [0]
        })

        cleaned, _ = clean_dataset(df)

        self.assertEqual(
            list(cleaned.columns),
            ["text", "toxic"]
        )


if __name__ == "__main__":
    unittest.main()