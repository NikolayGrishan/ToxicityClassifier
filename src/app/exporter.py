import os
from tempfile import NamedTemporaryFile
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from pathlib import Path
from typing import TypedDict

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment


class ExportRecord(TypedDict):
    source_row: int | None
    text: str
    label: int
    probability: float


class ExportError(Exception):
    """Ошибка сохранения результатов в Excel."""


def destination(file_path, source=None):
    path = Path(file_path)
    if not path.name or path.name.endswith((".", " ")):
        raise ExportError("Укажите имя файла.")
    if not path.suffix:
        path = path.with_suffix(".xlsx")
    if path.suffix.lower() != ".xlsx":
        raise ExportError("Выберите расширение .xlsx.")
    if source:
        original = Path(source)
        if path.resolve() == original.resolve() or (
            path.exists() and original.exists() and path.samefile(original)
        ):
            raise ExportError("Выберите другой файл, чтобы сохранить исходные данные.")
    return path


def export_results(results: list[ExportRecord], file_path: str | Path, *,
                   source=None, overwrite=False) -> Path:
    if not results:
        raise ExportError("Нет результатов для экспорта.")
    workbook = Workbook()
    temp = None
    try:
        path = destination(file_path, source)
        _fill(workbook, results)
        with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as handle:
            temp = Path(handle.name)
        workbook.save(temp)
        if overwrite:
            temp.replace(path)
        elif os.name == "nt":
            temp.rename(path)
        else:
            # Создание без замены, даже если файл появился во время записи.
            path.hardlink_to(temp)
        return path
    except ExportError:
        raise
    except Exception as error:
        raise ExportError(f"Не удалось сохранить Excel-файл: {error}") from error
    finally:
        workbook.close()
        if temp:
            temp.unlink(missing_ok=True)


def _fill(workbook, results):
    sheet = workbook.active
    sheet.title = "Результаты"

    headers = ("source_row", "text", "label", "probability")
    sheet.append(headers)

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="172554")
        cell.alignment = Alignment(vertical="center")

    for number, record in enumerate(results, 2):
        text = str(record["text"])
        if len(text) > 32767 or ILLEGAL_CHARACTERS_RE.search(text):
            raise ExportError(
                f"Запись {number - 1} содержит больше 32 767 символов "
                "или недопустимые управляющие символы. Файл не изменён."
            )
        sheet.append([
            record.get("source_row"),
            text,
            int(record["label"]),
            float(record["probability"]),
        ])
        # Принудительно сохраняем пользовательский текст как строку,
        # даже если он начинается с '=' и похож на формулу Excel.
        text_cell = sheet.cell(row=number, column=2)
        text_cell.data_type = "s"
        sheet.cell(row=number, column=4).number_format = "0.0%"

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.column_dimensions["A"].width = 14
    sheet.column_dimensions["B"].width = 80
    sheet.column_dimensions["C"].width = 12
    sheet.column_dimensions["D"].width = 16
