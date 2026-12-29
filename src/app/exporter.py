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


def export_results(results: list[ExportRecord], file_path: str | Path) -> Path:
    """Сохраняет результаты классификации в XLSX."""
    if not results:
        raise ExportError("Нет результатов для экспорта.")

    path = Path(file_path)
    if path.suffix.lower() != ".xlsx":
        path = path.with_suffix(".xlsx")

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Результаты"

    headers = ("source_row", "text", "label", "probability")
    sheet.append(headers)

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="172554")
        cell.alignment = Alignment(vertical="center")

    for record in results:
        sheet.append([
            record.get("source_row"),
            str(record["text"]),
            int(record["label"]),
            float(record["probability"]),
        ])
        # Принудительно сохраняем пользовательский текст как строку,
        # даже если он начинается с '=' и похож на формулу Excel.
        text_cell = sheet.cell(row=sheet.max_row, column=2)
        text_cell.data_type = "s"
        sheet.cell(row=sheet.max_row, column=4).number_format = "0.0%"

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.column_dimensions["A"].width = 14
    sheet.column_dimensions["B"].width = 80
    sheet.column_dimensions["C"].width = 12
    sheet.column_dimensions["D"].width = 16

    try:
        workbook.save(path)
    except Exception as error:
        raise ExportError(f"Не удалось сохранить Excel-файл: {error}") from error
    finally:
        workbook.close()

    return path
