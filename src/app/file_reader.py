
import csv
from pathlib import Path
from typing import TypedDict


class CommentRecord(TypedDict):
    source_row: int
    text: str


class FileReadResult(TypedDict):
    records: list[CommentRecord]
    skipped: int


class FileReadError(Exception):
    """Ошибка чтения файла с комментариями."""


def read_comments(file_path: str | Path) -> FileReadResult:
    """
    Читает комментарии из TXT, CSV или XLSX.

    TXT: одна запись на строку, нумерация с 1.
    CSV: столбец text, нумерация с 2.
    XLSX: первый лист, столбец text, нумерация с 2.

    Пустые значения пропускаются, дубликаты сохраняются.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileReadError(f"Файл не найден: {path}")

    extension = path.suffix.lower()

    try:
        if extension == ".txt":
            return _read_txt(path)

        if extension == ".csv":
            return _read_csv(path)

        if extension == ".xlsx":
            return _read_xlsx(path)

        raise FileReadError(
            "Неподдерживаемый формат. Выберите TXT, CSV или XLSX."
        )

    except FileReadError:
        raise
    except UnicodeDecodeError as error:
        raise FileReadError(
            "Не удалось прочитать файл: неподдерживаемая кодировка."
        ) from error
    except Exception as error:
        raise FileReadError(
            f"Ошибка чтения файла: {error}"
        ) from error


def _read_txt(path: Path) -> FileReadResult:
    records: list[CommentRecord] = []
    skipped = 0

    with path.open("r", encoding="utf-8-sig") as file:
        for row_number, line in enumerate(file, start=1):
            value = line.rstrip("\r\n")

            if not value.strip():
                skipped += 1
                continue

            records.append({
                "source_row": row_number,
                "text": value
            })

    return {"records": records, "skipped": skipped}



def _read_csv(path: Path) -> FileReadResult:
    records: list[CommentRecord] = []
    skipped = 0

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.reader(file, strict=True)

        headers = next(_csv_rows(reader), None)

        if headers is None or "text" not in headers:
            raise FileReadError(
                "В CSV-файле отсутствует обязательный столбец 'text'."
            )

        if headers.count("text") != 1:
            raise FileReadError("В заголовке должен быть ровно один столбец text.")
        text_column = headers.index("text")

        for row_number, row in enumerate(_csv_rows(reader), start=2):
            if row and len(row) != len(headers):
                raise FileReadError(
                    f"CSV, строка {reader.line_num}. Число полей не совпадает с заголовком. "
                    "Заключите текст с запятыми в двойные кавычки."
                )
            if not row:
                skipped += 1
                continue

            value = row[text_column]

            if not value.strip():
                skipped += 1
                continue

            records.append({
                "source_row": row_number,
                "text": value
            })

    return {"records": records, "skipped": skipped}



def _read_xlsx(path: Path) -> FileReadResult:
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise FileReadError(
            "Для чтения XLSX установите библиотеку openpyxl."
        ) from error

    records: list[CommentRecord] = []
    skipped = 0

    workbook = load_workbook(
        filename=path,
        read_only=True,
        data_only=False
    )

    try:
        sheet = workbook.worksheets[0]

        headers = next(
            sheet.iter_rows(
                min_row=1,
                max_row=1,
                values_only=True
            ),
            None
        )

        if headers is None or "text" not in headers:
            raise FileReadError(
                "В XLSX-файле отсутствует столбец 'text' на первом листе."
            )

        if headers.count("text") != 1:
            raise FileReadError("В заголовке должен быть ровно один столбец text.")
        text_column = headers.index("text") + 1

        for row_number, row in enumerate(
            sheet.iter_rows(min_row=2, values_only=False),
            start=2
        ):
            cell = row[text_column - 1] if len(row) >= text_column else None
            if cell is not None and cell.data_type in ("f", "e"):
                raise FileReadError(
                    f"XLSX, строка {row_number}. Замените формулу или ошибку текстом."
                )
            value = cell.value if cell is not None else None

            if value is None or not str(value).strip():
                skipped += 1
                continue

            records.append({
                "source_row": row_number,
                "text": str(value)
            })

    finally:
        workbook.close()

    return {"records": records, "skipped": skipped}


def _csv_rows(reader):
    try:
        yield from reader
    except csv.Error as error:
        raise FileReadError(
            f"Ошибка CSV около строки {reader.line_num}. Проверьте кавычки и длину полей."
        ) from error
