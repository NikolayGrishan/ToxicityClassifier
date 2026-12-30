import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook

from src.app.exporter import ExportError, export_results, destination
from src.app.file_reader import FileReadError, read_comments


class AppRegressionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "input.xlsx"
        self.record = dict(text="  =1+1  ", label=0, probability=0.1, source_row=None)

    def test_protect_source(self):
        self.path.write_bytes(b"original")
        for path in (self.path, self.path.with_suffix(".csv"), self.path.with_suffix("")):
            with self.assertRaises(ExportError):
                export_results([self.record], path, source=self.path, overwrite=True)
        self.assertEqual(self.path.read_bytes(), b"original")

    def test_invalid_extension(self):
        with self.assertRaises(ExportError):
            destination(self.path.with_suffix(".txt"))

    def test_no_implicit_overwrite(self):
        self.path.write_bytes(b"original")
        with self.assertRaises(ExportError):
            export_results([self.record], self.path)
        self.assertEqual(self.path.read_bytes(), b"original")

    def test_invalid_text_keeps_previous_file(self):
        self.path.write_bytes(b"original")
        for text in ("a"*32768, "a\x01b"):
            with self.assertRaises(ExportError):
                export_results([dict(self.record, text=text)], self.path, overwrite=True)
            self.assertEqual(self.path.read_bytes(), b"original")

    def test_limit_and_spaces(self):
        text = " " + "x"*32765 + " "
        export_results([dict(self.record, text=text)], self.path)
        self.assertEqual(read_comments(self.path)["records"][0]["text"], text)

    def test_csv_errors(self):
        path = self.path.with_suffix(".csv")
        for text in ('text\nhello,world', 'text,text\na,b', 'text\n"hello\nworld'):
            path.write_text(text, encoding="utf8")
            with self.assertRaises(FileReadError):
                read_comments(path)

    def test_multiline(self):
        path = self.path.with_suffix(".csv")
        path.write_bytes(b'text\n" hello,\nworld "\n')
        self.assertEqual(read_comments(path)["records"][0]["text"], " hello,\nworld ")

    def test_formula_and_duplicate_headers(self):
        for headers in (["text"], ["text", "text"]):
            book = Workbook()
            book.active.append(headers)
            book.active.append(["=1+1"])
            book.save(self.path)
            book.close()
            with self.assertRaises(FileReadError):
                read_comments(self.path)

    def test_incomplete_batch(self):
        from src.app.gui import classify_file
        path = self.path.with_suffix(".txt")
        path.write_text("a\nb")
        with patch("src.app.gui.predict_many", return_value=[]):
            with self.assertRaisesRegex(ValueError, "неполный пакет"):
                classify_file(path, lambda message: None)

    def test_failed_write(self):
        self.path.write_bytes(b"old")
        with patch.object(Workbook, "save", side_effect=OSError("disk")):
            with self.assertRaises(ExportError):
                export_results([self.record], self.path, overwrite=True)
        self.assertEqual(self.path.read_bytes(), b"old")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
