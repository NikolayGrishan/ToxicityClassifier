import customtkinter as ctk
from PIL import Image, ImageDraw

import queue
import threading
import ctypes
from ctypes import wintypes
import sys
from pathlib import Path

from tkinter import filedialog, messagebox, ttk

from src.ml.model_download import ensure_model, ModelError
from src.ml.predict_v9 import predict, predict_many
from src.app.file_reader import read_comments, FileReadError
from src.app.exporter import export_results, ExportError


COLORS = {
    "sidebar": "#172554",
    "sidebar_hover": "#263B70",
    "background": "#F3F6FC",
    "card": "#FFFFFF",
    "primary": "#3978F6",
    "primary_hover": "#2864D8",
    "text": "#17233D",
    "muted": "#8290A8",
    "border": "#E5EAF2",
    "danger": "#E5484D",
}


def run():
    # Очередь для обмена данными между потоками
    model_queue = queue.Queue()

    # Очередь для передачи результатов анализа в главный поток
    prediction_queue = queue.Queue()

    # История результатов проверки комментариев
    results_history = []

    # Путь к исходному файлу текущей истории результатов.
    # Нужен, чтобы запретить экспорт поверх входного файла.
    current_input_path = None


    # Загрузка модели в отдельном потоке
    def load_model_worker(archive=None):
        try:
            def report_progress(downloaded, total):
                model_queue.put(("progress", downloaded, total))

            ensure_model(
                progress_callback=report_progress,
                archive=archive
            )

            # Загружаем модель в память и проверяем её готовность
            from src.ml.predict_v9 import _load
            _load()

            model_queue.put(("ready", None))

        except Exception as error:
            model_queue.put(("error", str(error)))

        # Проверка комментария в отдельном потоке
    def prediction_worker(comment):

        try:
            result = predict(comment)

            prediction_queue.put(("success", comment, result))

        except Exception as error:
            prediction_queue.put(("error", str(error)))

    # Чтение файла и пакетная проверка комментариев в отдельном потоке.
    def file_prediction_worker(file_path):
        try:
            file_result = read_comments(file_path)
            records = file_result["records"]

            if not records:
                raise FileReadError(
                    "В выбранном файле не найдено непустых комментариев."
                )

            total = len(records)

            for start in range(0, total, 32):
                batch = records[start:start + 32]
                texts = [record["text"] for record in batch]
                predictions = predict_many(texts)

                prediction_queue.put((
                    "file_batch",
                    batch,
                    predictions,
                    total
                ))

            prediction_queue.put((
                "file_done",
                total,
                file_result["skipped"],
                file_path
            ))

        except Exception as error:
            prediction_queue.put(("file_error", str(error)))

    # Запуск проверки комментария
    def check_comment():
        comment = comment_field.get("1.0", "end").strip()

        if not comment:
            messagebox.showwarning(
                "Пустой комментарий",
                "Введите текст комментария для проверки."
            )
            return

        check_button.configure(state="disabled")
        open_button.configure(state="disabled")
        clear_button.configure(state="disabled")

        result_text.configure(
            text="Выполняется анализ комментария...",
            text_color=COLORS["muted"]
        )

        status.configure(
            text="●  Анализ комментария...",
            text_color=COLORS["primary"]
        )

        worker = threading.Thread(
            target=prediction_worker,
            args=(comment,),
            daemon=True
        )
        worker.start()

    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    root.title("Toxic — интеллектуальная модерация")
    root.geometry("1350x932+50+30")
    root.minsize(1100, 782)
    root.resizable(True, True)
    root.configure(fg_color=COLORS["background"])

    # Убираем стандартную системную шапку: оставляем только нашу панель.
    # Для окна без системной рамки используем overrideredirect.
    def remove_native_titlebar():
        try:
            root.overrideredirect(True)
            root.update_idletasks()
        except Exception:
            pass

    # Корректное закрытие приложения с подтверждением.
    # Определяем функцию до создания кнопки, которая её вызывает.
    def close_application():
        if messagebox.askyesno(
            "Выход из приложения",
            "Вы действительно хотите закрыть приложение?"
        ):
            root.destroy()

    # Основная сетка окна
    root.grid_columnconfigure(0, weight=0)
    root.grid_columnconfigure(1, weight=1)
    root.grid_rowconfigure(0, weight=0)
    root.grid_rowconfigure(1, weight=1)

    # Собственная верхняя панель окна.
    titlebar = ctk.CTkFrame(
        root, height=32, corner_radius=0,
        fg_color=COLORS["background"]
    )
    titlebar.grid(row=0, column=0, columnspan=2, sticky="ew")
    titlebar.grid_propagate(False)
    titlebar.grid_columnconfigure(1, weight=1)

    # Синий фирменный блок слева вместо стандартного заголовка окна.
    titlebar_brand = ctk.CTkFrame(
        titlebar, width=214, height=32, corner_radius=0,
        fg_color=COLORS["sidebar"]
    )
    titlebar_brand.grid(row=0, column=0, sticky="nsw")
    titlebar_brand.grid_propagate(False)

    # Для borderless-окна сохраняем обычный размер самостоятельно:
    # это надёжнее, чем переключать overrideredirect и системное состояние zoomed.
    window_state = {
        "maximized": False,
        "normal_geometry": None,
    }

    def minimize_window():
        # На время сворачивания возвращаем системное оформление,
        # чтобы Windows корректно убрала окно на панель задач.
        root.overrideredirect(False)
        root.iconify()

    def restore_window(_event=None):
        # После восстановления снова скрываем системную рамку.
        if root.state() == "normal":
            root.after(150, lambda: root.overrideredirect(True))

    def toggle_maximize():
        try:
            if window_state["maximized"]:
                if window_state["normal_geometry"]:
                    root.geometry(window_state["normal_geometry"])
                window_state["maximized"] = False
                maximize_button.configure(text="□")
            else:
                root.update_idletasks()
                window_state["normal_geometry"] = root.geometry()

                # Получаем рабочую область Windows без панели задач.
                rect = wintypes.RECT()
                SPI_GETWORKAREA = 0x0030
                user32 = ctypes.windll.user32
                if user32.SystemParametersInfoW(
                    SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
                ):
                    width = rect.right - rect.left
                    height = rect.bottom - rect.top
                    x, y = rect.left, rect.top
                else:
                    width = root.winfo_screenwidth()
                    height = root.winfo_screenheight()
                    x, y = 0, 0

                root.geometry(f"{width}x{height}+{x}+{y}")
                window_state["maximized"] = True
                maximize_button.configure(text="❐")
        except Exception:
            # При ошибке оставляем окно в текущем рабочем состоянии.
            window_state["maximized"] = False

    minimize_button = ctk.CTkButton(
        titlebar, text="—", width=44, height=32, corner_radius=0,
        fg_color="transparent", hover_color="#E1E7F1",
        text_color=COLORS["text"], font=("Segoe UI", 12),
        command=minimize_window
    )
    minimize_button.grid(row=0, column=2, sticky="ns")

    maximize_button = ctk.CTkButton(
        titlebar, text="□", width=44, height=32, corner_radius=0,
        fg_color="transparent", hover_color="#E1E7F1",
        text_color=COLORS["text"], font=("Segoe UI", 12),
        command=toggle_maximize
    )
    maximize_button.grid(row=0, column=3, sticky="ns")

    title_close_button = ctk.CTkButton(
        titlebar, text="×", width=48, height=32, corner_radius=0,
        fg_color="transparent", hover=False,
        text_color=COLORS["text"],
        font=("Segoe UI", 17), command=close_application
    )
    title_close_button.grid(row=0, column=4, sticky="ns")

    # Явное управление hover-состоянием: красный фон и белый крестик.
    title_close_button.bind(
        "<Enter>",
        lambda _event: title_close_button.configure(
            fg_color=COLORS["danger"], text_color="#FFFFFF"
        )
    )
    title_close_button.bind(
        "<Leave>",
        lambda _event: title_close_button.configure(
            fg_color="transparent", text_color=COLORS["text"]
        )
    )

    # Перетаскивание окна за верхнюю панель.
    drag_state = {"x": 0, "y": 0}

    def start_window_drag(event):
        if window_state["maximized"]:
            return
        drag_state["x"] = event.x_root - root.winfo_x()
        drag_state["y"] = event.y_root - root.winfo_y()

    def move_window(event):
        if window_state["maximized"]:
            return
        x = event.x_root - drag_state["x"]
        y = event.y_root - drag_state["y"]
        root.geometry(f"+{x}+{y}")

    titlebar.bind("<Button-1>", start_window_drag)
    titlebar.bind("<B1-Motion>", move_window)
    titlebar_brand.bind("<Button-1>", start_window_drag)
    titlebar_brand.bind("<B1-Motion>", move_window)
    root.bind("<Map>", restore_window)

    # Боковая панель
    sidebar = ctk.CTkFrame(
        root,
        width=230,
        corner_radius=0,
        fg_color=COLORS["sidebar"]
    )
    sidebar.grid(row=1, column=0, sticky="nsew")
    sidebar.grid_propagate(False)

    logo = ctk.CTkLabel(
        sidebar,
        text="◈  TOXIC",
        font=("Segoe UI", 25, "bold"),
        text_color="#FFFFFF"
    )
    logo.pack(anchor="w", padx=25, pady=(35, 5))

    subtitle = ctk.CTkLabel(
        sidebar,
        text="AI CONTENT MODERATION",
        font=("Segoe UI", 9, "bold"),
        text_color="#91A7D5"
    )
    subtitle.pack(anchor="w", padx=28, pady=(0, 40))

    menu_title = ctk.CTkLabel(
        sidebar,
        text="РАБОЧАЯ ОБЛАСТЬ",
        font=("Segoe UI", 9, "bold"),
        text_color="#91A7D5"
    )
    menu_title.pack(anchor="w", padx=25, pady=(0, 12))

    menu_button = ctk.CTkButton(
        sidebar,
        text="  Проверка комментариев",
        anchor="w",
        height=42,
        corner_radius=9,
        fg_color=COLORS["sidebar_hover"],
        hover_color="#30477F",
        text_color="#FFFFFF",
        font=("Segoe UI", 12, "bold")
    )
    menu_button.pack(fill="x", padx=15, pady=4)

    # Нижняя часть боковой панели
    sidebar_bottom = ctk.CTkFrame(
        sidebar,
        fg_color="transparent"
    )
    sidebar_bottom.pack(
        side="bottom",
        fill="x",
        padx=15,
        pady=20
    )

        # Создание белой иконки выхода
    exit_icon_image = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    exit_icon_draw = ImageDraw.Draw(exit_icon_image)

    # Контур двери
    exit_icon_draw.line(
        [(4, 3), (4, 21), (14, 21), (14, 3), (4, 3)],
        fill="#FFFFFF",
        width=2
    )

    # Стрелка
    exit_icon_draw.line(
        [(10, 12), (21, 12), (17, 8)],
        fill="#FFFFFF",
        width=2
    )
    exit_icon_draw.line(
        [(21, 12), (17, 16)],
        fill="#FFFFFF",
        width=2
    )

    exit_icon = ctk.CTkImage(
        light_image=exit_icon_image,
        dark_image=exit_icon_image,
        size=(18, 18)
    )

    exit_button = ctk.CTkButton(
        sidebar_bottom,
        text="Выйти из приложения",
        image=exit_icon,
        compound="left",
        anchor="w",
        height=44,
        corner_radius=10,
        border_width=1,
        border_color="#8F303B",
        fg_color="#7F2634",
        hover_color="#A83243",
        text_color="#FFFFFF",
        font=("Segoe UI", 12, "bold"),
        command=close_application
    )
    exit_button.pack(fill="x", pady=(0, 18))

    version = ctk.CTkLabel(
        sidebar_bottom,
        text="TOXICITY CLASSIFIER\nVersion 1.0",
        font=("Segoe UI", 10),
        text_color="#91A7D5",
        justify="left"
    )
    version.pack(anchor="w", padx=8)

    # Рабочая область
    content = ctk.CTkFrame(
        root,
        fg_color="transparent"
    )
    content.grid(
        row=1,
        column=1,
        sticky="nsew",
        padx=30,
        pady=22
    )

    content.grid_columnconfigure(0, weight=1)
    content.grid_rowconfigure(5, weight=1, minsize=120)

    # Заголовок
    header = ctk.CTkFrame(
        content,
        fg_color="transparent"
    )
    header.grid(row=0, column=0, sticky="ew")

    heading = ctk.CTkLabel(
        header,
        text="Проверка комментариев",
        font=("Segoe UI", 27, "bold"),
        text_color=COLORS["text"]
    )
    heading.pack(anchor="w")

    description = ctk.CTkLabel(
        content,
        text="Анализируйте текст с помощью интеллектуальной модели RuBERT 9.0",
        font=("Segoe UI", 12),
        text_color=COLORS["muted"]
    )
    description.grid(
        row=1,
        column=0,
        sticky="w",
        pady=(5, 12)
    )

    # Карточка состояния модели
    model_card = ctk.CTkFrame(
        content,
        fg_color=COLORS["card"],
        corner_radius=12,
        border_width=1,
        border_color=COLORS["border"]
    )
    model_card.grid(
        row=2,
        column=0,
        sticky="ew",
        pady=(0, 14)
    )
    model_card.grid_columnconfigure(1, weight=1)

    model_indicator = ctk.CTkLabel(
        model_card,
        text="●",
        font=("Segoe UI", 16),
        text_color=COLORS["muted"]
    )
    model_indicator.grid(
        row=0,
        column=0,
        padx=(18, 8),
        pady=(10, 2)
    )

    model_name = ctk.CTkLabel(
        model_card,
        text="RuBERT 9.0",
        font=("Segoe UI", 12, "bold"),
        text_color=COLORS["text"]
    )
    model_name.grid(
        row=0,
        column=1,
        sticky="w",
        pady=(10, 2)
    )

    model_version = ctk.CTkLabel(
        model_card,
        text="v0.9.0-rc.1",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    )
    model_version.grid(
        row=0,
        column=2,
        padx=18,
        pady=(10, 2)
    )

    model_status = ctk.CTkLabel(
        model_card,
        text="Модель ещё не загружена",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    )
    model_status.grid(
        row=1,
        column=1,
        sticky="w",
        pady=(0, 5)
    )

    model_progress = ctk.CTkProgressBar(
        model_card,
        height=6,
        corner_radius=5,
        progress_color=COLORS["primary"],
        fg_color="#E9EEF7"
    )
    model_progress.grid(
        row=2,
        column=1,
        columnspan=2,
        sticky="ew",
        padx=(0, 18),
        pady=(2, 12)
    )
    model_progress.set(0)

    # Карточка ввода
    input_card = ctk.CTkFrame(
        content,
        fg_color=COLORS["card"],
        corner_radius=16,
        border_width=1,
        border_color=COLORS["border"]
    )
    input_card.grid(
        row=3,
        column=0,
        sticky="ew"
    )
    input_card.grid_columnconfigure(0, weight=1)

    input_title = ctk.CTkLabel(
        input_card,
        text="Текст для анализа",
        font=("Segoe UI", 15, "bold"),
        text_color=COLORS["text"]
    )
    input_title.grid(
        row=0,
        column=0,
        sticky="w",
        padx=20,
        pady=(15, 7)
    )

    comment_field = ctk.CTkTextbox(
        input_card,
        height=85,
        corner_radius=10,
        border_width=1,
        border_color=COLORS["border"],
        fg_color="#FAFBFE",
        text_color=COLORS["text"],
        font=("Segoe UI", 13),
        wrap="word"
    )
    comment_field.grid(
        row=1,
        column=0,
        sticky="ew",
        padx=20,
        pady=4
    )

    # Кнопки действий
    buttons = ctk.CTkFrame(
        input_card,
        fg_color="transparent"
    )
    buttons.grid(
        row=2,
        column=0,
        sticky="w",
        padx=20,
        pady=(10, 15)
    )

    check_button = ctk.CTkButton(
        buttons,
        text="Проверить",
        width=125,
        height=38,
        corner_radius=9,
        fg_color=COLORS["primary"],
        hover_color=COLORS["primary_hover"],
        font=("Segoe UI", 12, "bold"),
        state="disabled",
        command=check_comment
    )
    check_button.pack(side="left", padx=(0, 8))

    # Выбор файла и запуск пакетной проверки.
    def open_file():
        nonlocal current_input_path

        path = filedialog.askopenfilename(
            title="Выберите файл для проверки",
            filetypes=[
                ("Поддерживаемые файлы", "*.txt *.csv *.xlsx"),
                ("Текстовые файлы", "*.txt"),
                ("CSV-файлы", "*.csv"),
                ("Excel-файлы", "*.xlsx"),
                ("Все файлы", "*.*")
            ]
        )

        if not path:
            return

        # Для нового файла начинаем отдельную историю результатов.
        clear()
        current_input_path = Path(path).resolve()

        check_button.configure(state="disabled")
        open_button.configure(state="disabled")
        clear_button.configure(state="disabled")

        selected_name = path.replace("\\\\", "/").split("/")[-1]
        result_text.configure(
            text=f"Чтение и анализ файла: {selected_name}",
            text_color=COLORS["muted"]
        )
        status.configure(
            text=f"●  Обработка файла: {selected_name}",
            text_color=COLORS["primary"]
        )

        worker = threading.Thread(
            target=file_prediction_worker,
            args=(path,),
            daemon=True
        )
        worker.start()

    open_button = ctk.CTkButton(
        buttons,
        text="Открыть файл",
        width=125,
        height=38,
        corner_radius=9,
        fg_color="#EEF2F8",
        hover_color="#E1E7F1",
        text_color=COLORS["text"],
        font=("Segoe UI", 12),
        state="disabled",
        command=open_file
    )
    open_button.pack(side="left", padx=(0, 8))

    # Сохранение текущих результатов в Excel.

    def export_current_results():
        if not results_history:
            messagebox.showwarning(
                "Нет результатов",
                "Сначала выполните проверку комментариев."
            )
            return

        path = filedialog.asksaveasfilename(
            title="Сохранить результаты в Excel",
            defaultextension=".xlsx",
            filetypes=[("Книга Excel", "*.xlsx")],
            initialfile="toxicity_results.xlsx",
            confirmoverwrite=False
        )

        if not path:
            return

        try:
            destination_path = Path(path).resolve()
        except OSError as error:
            messagebox.showerror("Ошибка экспорта", str(error))
            return

        # Защита исходного файла
        if current_input_path is not None:
            if destination_path == current_input_path:
                messagebox.showerror(
                    "Нельзя перезаписать исходный файл",
                    "Выберите другое имя или другую папку для сохранения. "
                    "Исходный файл с комментариями не будет изменён."
                )
                return

        # Подтверждение замены другого существующего файла
        if destination_path.exists():
            replace = messagebox.askyesno(
                "Подтверждение сохранения",
                f"Файл {destination_path.name} уже существует. "
                "Заменить его?"
            )
            if not replace:
                return

        try:
            saved_path = export_results(results_history, str(destination_path))
        except (ExportError, OSError, ValueError) as error:
            messagebox.showerror("Ошибка экспорта", str(error))
            return

        status.configure(
            text=f"● Результаты сохранены: {saved_path.name}",
            text_color="#16A36A"
        )

        messagebox.showinfo(
            "Экспорт завершён",
            f"Результаты сохранены в файл:\n{saved_path}"
        )


    export_button = ctk.CTkButton(
        buttons,
        text="Экспорт в Excel",
        width=135,
        height=38,
        corner_radius=9,
        fg_color="#EEF2F8",
        hover_color="#E1E7F1",
        text_color=COLORS["text"],
        font=("Segoe UI", 12),
        state="disabled",
        command=export_current_results
    )
    export_button.pack(side="left", padx=(0, 8))

    # Очистка интерфейса
    def clear():
        nonlocal current_input_path

        # Очищаем историю результатов и связанный с ней исходный файл.
        results_history.clear()
        current_input_path = None

        comment_field.delete("1.0", "end")

        result_text.configure(
            text="Введите комментарий и запустите проверку.",
            text_color=COLORS["muted"]
        )

        # Удаляем строки таблицы без пересоздания виджетов.
        for item_id in results_table.get_children():
            results_table.delete(item_id)

        checked_count.configure(text="0")
        toxic_count.configure(text="0")
        skipped_count.configure(text="0")

        status.configure(
            text="●  Ожидание проверки",
            text_color=COLORS["muted"]
        )

        export_button.configure(state="disabled")

    clear_button = ctk.CTkButton(
        buttons,
        text="Очистить",
        width=95,
        height=38,
        corner_radius=9,
        fg_color="#EEF2F8",
        hover_color="#E1E7F1",
        text_color=COLORS["text"],
        font=("Segoe UI", 12),
        command=clear
    )
    clear_button.pack(side="left")

    # Карточка результата
    result_card = ctk.CTkFrame(
        content,
        fg_color=COLORS["card"],
        corner_radius=16,
        border_width=1,
        border_color=COLORS["border"]
    )
    result_card.grid(
        row=4,
        column=0,
        sticky="ew",
        pady=(10, 5)
    )
    result_card.grid_columnconfigure(0, weight=1)

    result_title = ctk.CTkLabel(
        result_card,
        text="Результат анализа",
        font=("Segoe UI", 15, "bold"),
        text_color=COLORS["text"]
    )
    result_title.grid(
        row=0,
        column=0,
        sticky="w",
        padx=18,
        pady=(9, 3)
    )

    result_text = ctk.CTkLabel(
        result_card,
        text="Введите комментарий и запустите проверку.",
        font=("Segoe UI", 12),
        text_color=COLORS["muted"]
    )
    result_text.grid(
        row=1,
        column=0,
        sticky="w",
        padx=18,
        pady=(2, 8)
    )

    # Карточка таблицы
    table_card = ctk.CTkFrame(
        content,
        fg_color=COLORS["card"],
        corner_radius=16,
        border_width=1,
        border_color=COLORS["border"]
    )
    table_card.grid(
        row=5,
        column=0,
        sticky="nsew"
    )
    table_card.grid_columnconfigure(0, weight=1)
    table_card.grid_rowconfigure(1, weight=1, minsize=170)

    table_title = ctk.CTkLabel(
        table_card,
        text="История результатов",
        font=("Segoe UI", 14, "bold"),
        text_color=COLORS["text"]
    )
    table_title.grid(
        row=0,
        column=0,
        sticky="w",
        padx=18,
        pady=(12, 8)
    )

    # Таблица результатов на ttk.Treeview рассчитана на большое количество строк.
    table_style = ttk.Style(root)
    table_style.theme_use("clam")
    table_style.configure(
        "Toxic.Treeview",
        background="#F8FAFE",
        fieldbackground="#F8FAFE",
        foreground=COLORS["text"],
        rowheight=32,
        font=("Segoe UI", 10),
        borderwidth=0,
        relief="flat"
    )
    # Убираем стандартный внешний элемент рамки ttk.Treeview.
    # Оставляем только область данных, чтобы таблица сливалась с карточкой.
    table_style.layout(
        "Toxic.Treeview",
        [("Treeview.treearea", {"sticky": "nswe"})]
    )
    table_style.configure(
        "Toxic.Treeview.Heading",
        background="#E7EDF8",
        foreground=COLORS["text"],
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        padding=(6, 9)
    )
    table_style.map(
        "Toxic.Treeview",
        background=[("selected", "#DCE8FF")],
        foreground=[("selected", COLORS["text"])]
    )
    table_style.map(
        "Toxic.Treeview.Heading",
        background=[("active", "#DCE5F4")]
    )

    table_frame = ctk.CTkFrame(
        table_card,
        fg_color="#F8FAFE",
        corner_radius=8,
        border_width=0
    )
    table_frame.grid(
        row=1,
        column=0,
        sticky="nsew",
        padx=12,
        pady=(0, 12)
    )
    table_frame.grid_rowconfigure(0, weight=1)
    table_frame.grid_columnconfigure(0, weight=1)

    results_table = ttk.Treeview(
        table_frame,
        columns=("number", "text", "class", "probability"),
        show="headings",
        style="Toxic.Treeview",
        height=6
    )
    results_table.heading("number", text="№", anchor="center")
    results_table.heading("text", text="Текст", anchor="w")
    results_table.heading("class", text="Класс", anchor="center")
    results_table.heading("probability", text="Вероятность", anchor="center")

    results_table.column("number", width=55, minwidth=45, stretch=False, anchor="center")
    results_table.column("text", width=620, minwidth=200, stretch=True, anchor="w")
    results_table.column("class", width=130, minwidth=110, stretch=False, anchor="center")
    results_table.column("probability", width=130, minwidth=110, stretch=False, anchor="center")

    results_table.tag_configure("toxic", foreground=COLORS["danger"])
    results_table.tag_configure("non_toxic", foreground="#168A5B")

    table_scrollbar = ctk.CTkScrollbar(
        table_frame,
        orientation="vertical",
        command=results_table.yview,
        width=12,
        corner_radius=6,
        fg_color="#F8FAFE",
        button_color="#C5D0E0",
        button_hover_color="#91A4C0"
    )
    results_table.configure(yscrollcommand=table_scrollbar.set)
    results_table.grid(row=0, column=0, sticky="nsew")
    table_scrollbar.grid(row=0, column=1, sticky="ns")

    # Счётчики
    counters = ctk.CTkFrame(
        content,
        fg_color="transparent"
    )
    counters.grid(
        row=6,
        column=0,
        sticky="ew",
        pady=(8, 0)
    )

    counters.grid_columnconfigure((0, 1, 2), weight=1)

    checked_count = ctk.CTkLabel(
        counters,
        text="0",
        font=("Segoe UI", 13, "bold"),
        text_color=COLORS["text"]
    )
    checked_count.grid(row=0, column=0)

    toxic_count = ctk.CTkLabel(
        counters,
        text="0",
        font=("Segoe UI", 13, "bold"),
        text_color=COLORS["danger"]
    )
    toxic_count.grid(row=0, column=1)

    skipped_count = ctk.CTkLabel(
        counters,
        text="0",
        font=("Segoe UI", 13, "bold"),
        text_color=COLORS["text"]
    )
    skipped_count.grid(row=0, column=2)

    ctk.CTkLabel(
        counters,
        text="Проверено",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    ).grid(row=1, column=0, pady=(2, 5))

    ctk.CTkLabel(
        counters,
        text="Токсичных",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    ).grid(row=1, column=1, pady=(2, 5))

    ctk.CTkLabel(
        counters,
        text="Пропущено",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    ).grid(row=1, column=2, pady=(2, 5))

    # Общий статус
    status = ctk.CTkLabel(
        content,
        text="●  Ожидание проверки",
        font=("Segoe UI", 10),
        text_color=COLORS["muted"]
    )
    status.grid(
        row=7,
        column=0,
        sticky="w",
        pady=(5, 0)
    )


    # Обработка сообщений от потока загрузки модели
    def check_model_queue():
        nonlocal model_loading
        try:
            while True:
                message = model_queue.get_nowait()
                event = message[0]

                if event == "progress":
                    downloaded = message[1]
                    total = message[2]

                    if total > 0:
                        progress = downloaded / total
                        model_progress.set(progress)

                        downloaded_mb = downloaded / (1024 ** 2)
                        total_mb = total / (1024 ** 2)

                        model_status.configure(
                            text=(
                                f"Загрузка модели: "
                                f"{downloaded_mb:.1f} / {total_mb:.1f} МБ"
                            ),
                            text_color=COLORS["muted"]
                        )

                elif event == "ready":
                    model_loading = False
                    model_progress.set(1)
                    retry_model_button.grid_remove()
                    archive_model_button.grid_remove()

                    model_indicator.configure(
                        text_color="#16A36A"
                    )

                    model_status.configure(
                        text="Модель готова к работе",
                        text_color="#16A36A"
                    )

                    check_button.configure(state="normal")
                    open_button.configure(state="normal")

                    status.configure(
                        text="●  Модель загружена. Можно проверять комментарии.",
                        text_color="#16A36A"
                    )

                elif event == "error":
                    model_loading = False
                    model_progress.set(0)
                    retry_model_button.grid()
                    archive_model_button.grid()

                    model_indicator.configure(
                        text_color=COLORS["danger"]
                    )

                    model_status.configure(
                        text="Ошибка загрузки модели",
                        text_color=COLORS["danger"]
                    )

                    status.configure(
                        text="●  Не удалось подготовить модель",
                        text_color=COLORS["danger"]
                    )

                    messagebox.showerror(
                        "Ошибка модели RuBERT 9.0",
                        message[1]
                    )

        except queue.Empty:
            pass

        root.after(100, check_model_queue)

    # Добавление результата в быструю таблицу Treeview.
    def add_result_to_table(comment, result, source_row=None):
        row_number = (
            source_row if source_row is not None
            else len(results_history)
        )
        is_toxic = result["is_toxic"]
        class_text = "Токсичный" if is_toxic else "Не токсичный"
        probability_text = f"{result['probability'] * 100:.1f}%"
        tag = "toxic" if is_toxic else "non_toxic"

        results_table.insert(
            "",
            "end",
            values=(row_number, comment, class_text, probability_text),
            tags=(tag,)
        )

        # Обработка результатов проверки комментариев
    def check_prediction_queue():
        nonlocal current_input_path

        processed_messages = 0
        max_messages_per_tick = 4
        try:
            while processed_messages < max_messages_per_tick:
                message = prediction_queue.get_nowait()
                processed_messages += 1
                event = message[0]

                if event == "success":
                    comment = message[1]
                    result = message[2]

                                        # Сохраняем результат в истории
                    results_history.append({
                        "source_row": None,
                        "text": comment,
                        "label": result["label"],
                        "is_toxic": result["is_toxic"],
                        "probability": result["probability"]
                    })

                    # Добавляем результат в таблицу
                    add_result_to_table(comment, result)
                    export_button.configure(state="normal")

                    # Обновляем счётчики
                    checked_count.configure(
                        text=str(len(results_history))
                    )

                    toxic_total = sum(
                        1 for item in results_history
                        if item["is_toxic"]
                    )

                    toxic_count.configure(
                        text=str(toxic_total)
                    )

                    is_toxic = result["is_toxic"]
                    probability = result["probability"]

                    if is_toxic:
                        result_text.configure(
                            text=(
                                f"Обнаружен токсичный комментарий\n"
                                f"Вероятность токсичности: {probability * 100:.1f}%"
                            ),
                            text_color=COLORS["danger"]
                        )
                    else:
                        result_text.configure(
                            text=(
                                f"Комментарий не является токсичным\n"
                                f"Вероятность токсичности: {probability * 100:.1f}%"
                            ),
                            text_color="#16A36A"
                        )

                    status.configure(
                        text="●  Анализ комментария завершён",
                        text_color="#16A36A"
                    )

                    check_button.configure(state="normal")
                    open_button.configure(state="normal")
                    clear_button.configure(state="normal")

                elif event == "file_batch":
                    batch_records = message[1]
                    batch_predictions = message[2]
                    total_records = message[3]

                    for record, result in zip(batch_records, batch_predictions):
                        comment = record["text"]
                        source_row = record["source_row"]

                        results_history.append({
                            "source_row": source_row,
                            "text": comment,
                            "label": result["label"],
                            "is_toxic": result["is_toxic"],
                            "probability": result["probability"]
                        })

                        add_result_to_table(
                            comment,
                            result,
                            source_row=source_row
                        )

                    checked_count.configure(text=str(len(results_history)))
                    toxic_total = sum(
                        1 for item in results_history
                        if item["is_toxic"]
                    )
                    toxic_count.configure(text=str(toxic_total))
                    processed_total = len(results_history)
                    result_text.configure(
                        text=(
                            f"Обработка файла: {processed_total} из "
                            f"{total_records} комментариев."
                        ),
                        text_color=COLORS["muted"]
                    )
                    status.configure(
                        text=f"●  Проверено {processed_total} из {total_records}",
                        text_color=COLORS["primary"]
                    )

                elif event == "file_done":
                    total = message[1]
                    skipped = message[2]
                    file_path = message[3]
                    selected_name = file_path.replace("\\\\", "/").split("/")[-1]

                    skipped_count.configure(text=str(skipped))
                    result_text.configure(
                        text=(
                            f"Обработка файла завершена. "
                            f"Проверено комментариев: {total}."
                        ),
                        text_color="#16A36A"
                    )
                    status.configure(
                        text=f"●  Файл обработан: {selected_name}",
                        text_color="#16A36A"
                    )

                    check_button.configure(state="normal")
                    open_button.configure(state="normal")
                    clear_button.configure(state="normal")
                    export_button.configure(
                        state="normal" if results_history else "disabled"
                    )

                elif event == "file_error":
                    # Не оставляем частичные результаты неудачной обработки файла.
                    results_history.clear()
                    current_input_path = None
                    for item_id in results_table.get_children():
                        results_table.delete(item_id)
                    checked_count.configure(text="0")
                    toxic_count.configure(text="0")
                    skipped_count.configure(text="0")
                    export_button.configure(state="disabled")

                    result_text.configure(
                        text="Не удалось обработать файл.",
                        text_color=COLORS["danger"]
                    )
                    status.configure(
                        text="●  Ошибка обработки файла",
                        text_color=COLORS["danger"]
                    )

                    check_button.configure(state="normal")
                    open_button.configure(state="normal")
                    clear_button.configure(state="normal")

                    messagebox.showerror(
                        "Ошибка обработки файла",
                        message[1]
                    )

                elif event == "error":
                    # Не оставляем предыдущие результаты после ошибки
                    # одиночной проверки: они больше не относятся
                    # к текущей операции.
                    results_history.clear()
                    current_input_path = None

                    for item_id in results_table.get_children():
                        results_table.delete(item_id)

                    checked_count.configure(text="0")
                    toxic_count.configure(text="0")
                    skipped_count.configure(text="0")
                    export_button.configure(state="disabled")

                    result_text.configure(
                        text="Не удалось выполнить анализ.",
                        text_color=COLORS["danger"]
                    )

                    status.configure(
                        text="●  Ошибка анализа",
                        text_color=COLORS["danger"]
                    )

                    check_button.configure(state="normal")
                    open_button.configure(state="normal")
                    clear_button.configure(state="normal")

                    messagebox.showerror(
                        "Ошибка анализа",
                        message[1]
                    )

        except queue.Empty:
            pass

        # Ограничиваем объём работы за один проход, чтобы Tkinter
        # успевал обрабатывать перерисовку окна и действия пользователя.
        delay = 10 if not prediction_queue.empty() else 100
        root.after(delay, check_prediction_queue)

    model_loading = False

        # Ручной выбор архива модели
    def select_model_archive():
        nonlocal model_loading

        archive_path = filedialog.askopenfilename(
            title="Выберите архив модели RuBERT 9.0",
            filetypes=[
                ("Архивы ZIP", "*.zip"),
                ("Все файлы", "*.*")
            ]
        )

        if archive_path:
            if model_loading:
                return

            model_loading = True

            model_status.configure(
                text="Установка модели из архива...",
                text_color=COLORS["muted"]
            )

            model_indicator.configure(
                text_color=COLORS["primary"]
            )

            check_button.configure(state="disabled")

            retry_model_button.grid_remove()
            archive_model_button.grid_remove()

            worker = threading.Thread(
                target=load_model_worker,
                args=(archive_path,),
                daemon=True
            )
            worker.start()

    # Запускаем загрузку модели в отдельном потоке
    def start_model_loading():
        nonlocal model_loading

        if model_loading:
            return

        model_loading = True
        retry_model_button.grid_remove()
        archive_model_button.grid_remove()
        model_status.configure(
            text="Проверка и подготовка модели...",
            text_color=COLORS["muted"]
        )

        model_indicator.configure(
            text_color=COLORS["primary"]
        )

        check_button.configure(state="disabled")

        worker = threading.Thread(
            target=load_model_worker,
            daemon=True
        )
        worker.start()

    # Кнопка повторной загрузки модели
    retry_model_button = ctk.CTkButton(
        model_card,
        text="Повторить загрузку",
        width=160,
        height=30,
        corner_radius=8,
        fg_color=COLORS["primary"],
        hover_color=COLORS["primary_hover"],
        font=("Segoe UI", 11, "bold"),
        command=start_model_loading
    )
    archive_model_button = ctk.CTkButton(
        model_card,
        text="Выбрать архив",
        width=130,
        height=30,
        corner_radius=8,
        fg_color="#EEF2F8",
        hover_color="#E1E7F1",
        text_color=COLORS["text"],
        font=("Segoe UI", 11),
        command=select_model_archive
    )
    archive_model_button.grid(
        row=3,
        column=2,
        sticky="w",
        padx=(0, 18),
        pady=(0, 12)
    )

    retry_model_button.grid(
        row=3,
        column=1,
        sticky="w",
        padx=(0, 18),
        pady=(0, 12)
    )
    retry_model_button.grid_remove()
    archive_model_button.grid_remove()

    root.protocol("WM_DELETE_WINDOW", close_application)

    # Убираем стандартную шапку после создания окна.
    root.after(250, remove_native_titlebar)

    # Начинаем проверку очередей и загрузку модели
    check_model_queue()
    check_prediction_queue()
    start_model_loading()

    root.mainloop()


if __name__ == "__main__":
    run()
