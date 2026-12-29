import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ml.data_loader import load_split, load_training_data


class LoaderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.train = self.directory / "train.csv"
        self.validation = self.directory / "validation.csv"
        self.train.write_text('text,toxic\n"Спасибо, Пётр!",0\nТы груб,1\n', encoding="utf-8-sig")
        self.validation.write_text("text,toxic\nNA,0\nИдиот,1\n", encoding="utf-8")

    def test_training_without_test_file(self):
        train, validation = load_training_data(self.directory)
        self.assertEqual(train["text"].tolist(), ["Спасибо, Пётр!", "Ты груб"])
        self.assertEqual(train["toxic"].tolist(), [0, 1])
        self.assertEqual(validation.loc[0, "text"], "NA")

    def test_missing_file(self):
        self.assertRaisesRegex(FileNotFoundError, "test.csv", load_split, self.directory / "test.csv")

    def test_invalid_csv(self):
        cases = [
            ("text;toxic\n", "заголовок"),
            ("text,toxic\n", "нет комментариев"),
            ("text,toxic\nПривет,0\n", "оба класса"),
            ("text,toxic\n   ,0\n", "пустой комментарий"),
            ("text,toxic\nПривет,2\n", "0 или 1"),
            ("text,toxic\nПривет,0,1\n", "два поля"),
            ('text,toxic\n"Привет,0', "ошибка CSV"),
            ("text,toxic\nТы груб,1\n ты  ГРУБ ,0", "повтор"),
        ]
        for data, message in cases:
            with self.subTest(message=message):
                self.train.write_text(data, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_split(self.train)

    def test_wrong_encoding(self):
        self.train.write_bytes(b"text,toxic\n\xff,0")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_split(self.train)

    def test_validation_overlap(self):
        self.validation.write_text("text,toxic\nТЫ   груб,1\nПривет,0", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "общих комментариев"):
            load_training_data(self.directory)
