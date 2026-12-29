import csv
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook, load_workbook

from src.app.file_reader import FileReadError, read_comments
from src.app.exporter import ExportError, export_results


class FileReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def test_reads_txt_and_preserves_source_rows(self):
        path = self.directory / "comments.txt"
        path.write_text(
            "Первый комментарий\n\nВторой комментарий\n",
            encoding="utf-8",
        )

        result = read_comments(path)

        self.assertEqual(
            result["records"],
            [
                {"source_row": 1, "text": "Первый комментарий"},
                {"source_row": 3, "text": "Второй комментарий"},
            ],
        )
        self.assertEqual(result["skipped"], 1)

    def test_reads_csv_with_utf8_bom_and_preserves_source_rows(self):
        path = self.directory / "comments.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["text"])
            writer.writerow(["Первый комментарий"])
            writer.writerow([""])
            writer.writerow(["Второй комментарий"])

        result = read_comments(path)

        self.assertEqual(
            result["records"],
            [
                {"source_row": 2, "text": "Первый комментарий"},
                {"source_row": 4, "text": "Второй комментарий"},
            ],
        )
        self.assertEqual(result["skipped"], 1)

    def test_reads_xlsx_first_sheet_and_preserves_source_rows(self):
        path = self.directory / "comments.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["text"])
        sheet.append(["Первый комментарий"])
        sheet.append([None])
        sheet.append(["Второй комментарий"])
        workbook.save(path)
        workbook.close()

        result = read_comments(path)

        self.assertEqual(
            result["records"],
            [
                {"source_row": 2, "text": "Первый комментарий"},
                {"source_row": 4, "text": "Второй комментарий"},
            ],
        )
        self.assertEqual(result["skipped"], 1)

    def test_preserves_duplicate_comments(self):
        path = self.directory / "duplicates.txt"
        path.write_text("Повтор\nПовтор\n", encoding="utf-8")

        result = read_comments(path)

        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(
            [record["text"] for record in result["records"]],
            ["Повтор", "Повтор"],
        )
        self.assertEqual(
            [record["source_row"] for record in result["records"]],
            [1, 2],
        )

    def test_empty_txt_returns_no_records_and_counts_blank_lines(self):
        path = self.directory / "empty.txt"
        path.write_text("\n  \n", encoding="utf-8")

        result = read_comments(path)

        self.assertEqual(result["records"], [])
        self.assertEqual(result["skipped"], 2)

    def test_csv_without_text_column_raises_file_read_error(self):
        path = self.directory / "wrong_column.csv"
        path.write_text("comment\nТекст\n", encoding="utf-8")

        with self.assertRaisesRegex(FileReadError, "столбец 'text'"):
            read_comments(path)

    def test_unsupported_extension_raises_file_read_error(self):
        path = self.directory / "comments.pdf"
        path.write_text("not a supported file", encoding="utf-8")

        with self.assertRaisesRegex(FileReadError, "Неподдерживаемый формат"):
            read_comments(path)

    def test_missing_file_raises_file_read_error(self):
        path = self.directory / "missing.txt"

        with self.assertRaisesRegex(FileReadError, "Файл не найден"):
            read_comments(path)

    def test_invalid_utf8_raises_file_read_error(self):
        path = self.directory / "bad_encoding.csv"
        path.write_bytes(b"text\n\xff\xfe\xfa")

        with self.assertRaisesRegex(FileReadError, "неподдерживаемая кодировка"):
            read_comments(path)


class ExporterTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def test_exports_expected_columns_and_numeric_values(self):
        path = self.directory / "results.xlsx"
        results = [
            {
                "source_row": 2,
                "text": "Ты молодец!",
                "label": 0,
                "probability": 0.023,
            },
            {
                "source_row": 3,
                "text": "Ты идиот!",
                "label": 1,
                "probability": 0.903,
            },
        ]

        saved_path = export_results(results, path)

        self.assertEqual(saved_path, path)
        workbook = load_workbook(path, data_only=False)
        self.addCleanup(workbook.close)
        sheet = workbook["Результаты"]

        self.assertEqual(
            [cell.value for cell in sheet[1]],
            ["source_row", "text", "label", "probability"],
        )
        self.assertEqual(sheet["A2"].value, 2)
        self.assertEqual(sheet["B2"].value, "Ты молодец!")
        self.assertEqual(sheet["C2"].value, 0)
        self.assertIsInstance(sheet["C2"].value, int)
        self.assertAlmostEqual(sheet["D2"].value, 0.023)
        self.assertIsInstance(sheet["D2"].value, float)
        self.assertEqual(sheet["D2"].number_format, "0.0%")
        self.assertEqual(sheet["A3"].value, 3)
        self.assertEqual(sheet["C3"].value, 1)

    def test_exports_formula_like_text_as_string_not_formula(self):
        path = self.directory / "formula.xlsx"
        results = [
            {
                "source_row": 2,
                "text": "=1+1",
                "label": 0,
                "probability": 0.1,
            }
        ]

        export_results(results, path)

        workbook = load_workbook(path, data_only=False)
        self.addCleanup(workbook.close)
        cell = workbook["Результаты"]["B2"]

        self.assertEqual(cell.value, "=1+1")
        self.assertEqual(cell.data_type, "s")

    def test_empty_results_raise_export_error(self):
        path = self.directory / "empty.xlsx"

        with self.assertRaisesRegex(ExportError, "Нет результатов"):
            export_results([], path)

        self.assertFalse(path.exists())

    def test_adds_xlsx_extension_when_missing(self):
        path_without_extension = self.directory / "results"
        results = [
            {
                "source_row": None,
                "text": "Одиночный комментарий",
                "label": 0,
                "probability": 0.02,
            }
        ]

        saved_path = export_results(results, path_without_extension)

        self.assertEqual(saved_path.suffix, ".xlsx")
        self.assertTrue(saved_path.is_file())

    def test_single_comment_can_have_empty_source_row(self):
        path = self.directory / "single.xlsx"
        results = [
            {
                "source_row": None,
                "text": "Одиночный комментарий",
                "label": 0,
                "probability": 0.02,
            }
        ]

        export_results(results, path)

        workbook = load_workbook(path, data_only=False)
        self.addCleanup(workbook.close)
        sheet = workbook["Результаты"]

        self.assertIsNone(sheet["A2"].value)
        self.assertEqual(sheet["B2"].value, "Одиночный комментарий")


if __name__ == "__main__":
    unittest.main()
