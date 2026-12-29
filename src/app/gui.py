
import customtkinter as ctk
from tkinter import filedialog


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
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    root.title("Toxic — интеллектуальная модерация")
    root.geometry("1150x760+100+80")
    root.minsize(900, 600)
    root.resizable(True, True)
    root.configure(fg_color=COLORS["background"])

    # Основная сетка окна
    root.grid_columnconfigure(0, weight=0)
    root.grid_columnconfigure(1, weight=1)
    root.grid_rowconfigure(0, weight=1)

    # Боковая панель
    sidebar = ctk.CTkFrame(
        root,
        width=230,
        corner_radius=0,
        fg_color=COLORS["sidebar"]
    )
    sidebar.grid(row=0, column=0, sticky="nsew")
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

    files_button = ctk.CTkButton(
        sidebar,
        text="  Проверка файлов",
        anchor="w",
        height=42,
        corner_radius=9,
        fg_color="transparent",
        hover_color=COLORS["sidebar_hover"],
        text_color="#C6D2EA",
        font=("Segoe UI", 12)
    )
    files_button.pack(fill="x", padx=15, pady=4)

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

    exit_button = ctk.CTkButton(
        sidebar_bottom,
        text="  ⏻   Выйти из приложения",
        anchor="w",
        height=44,
        corner_radius=10,
        border_width=1,
        border_color="#8F303B",
        fg_color="#7F2634",
        hover_color="#A83243",
        text_color="#FFFFFF",
        font=("Segoe UI", 12, "bold"),
        command=root.destroy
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
        row=0,
        column=1,
        sticky="nsew",
        padx=30,
        pady=22
    )

    content.grid_columnconfigure(0, weight=1)
    content.grid_rowconfigure(5, weight=1)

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
        state="disabled"
    )
    check_button.pack(side="left", padx=(0, 8))

    # Выбор файла пока только открывает диалог.
    # Чтение и обработка будут реализованы на следующих этапах.
    def open_file():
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

        if path:
            selected_name = path.replace("\\", "/").split("/")[-1]
            status.configure(
                text=f"●  Выбран файл: {selected_name}. Обработка пока не подключена.",
                text_color=COLORS["muted"]
            )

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
        command=open_file
    )
    open_button.pack(side="left", padx=(0, 8))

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
        state="disabled"
    )
    export_button.pack(side="left", padx=(0, 8))

    # Очистка интерфейса
    def clear():
        comment_field.delete("1.0", "end")

        result_text.configure(
            text="Введите комментарий и запустите проверку.",
            text_color=COLORS["muted"]
        )

        for widget in table_rows.winfo_children():
            widget.destroy()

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
    table_card.grid_rowconfigure(2, weight=1)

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

    # Отдельная область заголовков таблицы
    table_header = ctk.CTkFrame(
        table_card,
        fg_color="#E7EDF8",
        corner_radius=6
    )
    table_header.grid(
        row=1,
        column=0,
        sticky="ew",
        padx=15,
        pady=(0, 5)
    )

    table_header.grid_columnconfigure(0, weight=0, minsize=45)
    table_header.grid_columnconfigure(1, weight=1, minsize=200)
    table_header.grid_columnconfigure(2, weight=0, minsize=120)
    table_header.grid_columnconfigure(3, weight=0, minsize=130)

    headers = ["№", "Текст", "Класс", "Вероятность"]

    for column, header_text in enumerate(headers):
        header_label = ctk.CTkLabel(
            table_header,
            text=header_text,
            font=("Segoe UI", 11, "bold"),
            text_color=COLORS["text"],
            anchor="w" if column == 1 else "center"
        )
        header_label.grid(
            row=0,
            column=column,
            sticky="ew",
            padx=3,
            pady=8
        )

    # Область строк с вертикальной прокруткой

    # Область строк с вертикальной прокруткой
    table_scroll = ctk.CTkScrollableFrame(
        table_card,
        fg_color="#F8FAFE",
        corner_radius=8,
        border_width=1,
        border_color=COLORS["border"],
        height=100
    )
    table_scroll.grid(
        row=2,
        column=0,
        sticky="nsew",
        padx=12,
        pady=(0, 12)
    )


    table_scroll.grid_columnconfigure(0, weight=0, minsize=45)
    table_scroll.grid_columnconfigure(1, weight=1, minsize=200)
    table_scroll.grid_columnconfigure(2, weight=0, minsize=120)
    table_scroll.grid_columnconfigure(3, weight=0, minsize=130)

    # Контейнер для строк таблицы
    table_rows = ctk.CTkFrame(
        table_scroll,
        fg_color="transparent"
    )
    table_rows.grid(
        row=0,
        column=0,
        columnspan=4,
        sticky="ew"
    )

    table_rows.grid_columnconfigure(0, weight=0, minsize=45)
    table_rows.grid_columnconfigure(1, weight=1, minsize=200)
    table_rows.grid_columnconfigure(2, weight=0, minsize=120)
    table_rows.grid_columnconfigure(3, weight=0, minsize=130)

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

    root.mainloop()


if __name__ == "__main__":
    run()
