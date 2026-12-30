"""Окно модерации. Только главный поток обращается к Tk."""
import ctypes
from ctypes import wintypes
import queue
import threading
from pathlib import Path
from tkinter.font import Font
from tkinter import Canvas, EventType, filedialog, messagebox, ttk

import customtkinter as ctk

from src.app.exporter import ExportError, destination, export_results
from src.app.file_reader import FileReadError, read_comments
from src.ml.model_download import ensure_model
from src.ml.predict_v9 import _load, predict, predict_many

INK, MUTED, BLUE = "#172554", "#475978", "#245AD5"
RED, GREEN, BG = "#B42336", "#08754D", "#F1F5FC"


def apply_taskbar_style(root):
    """Apply taskbar/Alt+Tab styles to the real Windows top-level HWND."""
    if not hasattr(ctypes, "windll"):
        return

    root.update_idletasks()
    user32 = ctypes.windll.user32

    # winfo_id() can return Tk's client child window. wm_frame() returns
    # the native top-level frame that Windows uses for Alt+Tab/taskbar.
    try:
        hwnd_value = int(str(root.wm_frame()), 0)
    except (TypeError, ValueError, AttributeError):
        hwnd_value = int(root.winfo_id())
    hwnd = wintypes.HWND(hwnd_value)

    get_style = user32.GetWindowLongW
    set_style = user32.SetWindowLongW
    get_style.argtypes = (wintypes.HWND, ctypes.c_int)
    get_style.restype = wintypes.LONG
    set_style.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.LONG)
    set_style.restype = wintypes.LONG

    exstyle_index = -20  # GWL_EXSTYLE
    ws_ex_toolwindow = 0x00000080
    ws_ex_appwindow = 0x00040000
    style = get_style(hwnd, exstyle_index)
    style = (style & ~ws_ex_toolwindow) | ws_ex_appwindow
    set_style(hwnd, exstyle_index, style)

    # Force Windows to refresh the taskbar representation.
    flags = 0x0001 | 0x0002 | 0x0004 | 0x0020
    set_position = user32.SetWindowPos
    set_position.argtypes = (
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, wintypes.UINT,
    )
    set_position.restype = wintypes.BOOL
    set_position(hwnd, None, 0, 0, 0, 0, flags)


def percent(value):
    return f"{value:.1%}".replace(".", ",").replace("%", " %")


def classify_file(path, progress):
    data = read_comments(path)
    records = data["records"]
    if not records:
        raise FileReadError("Нет непустых комментариев.")
    for start in range(0, len(records), 32):
        batch = records[start:start + 32]
        predictions = predict_many([item["text"] for item in batch])
        if len(predictions) != len(batch):
            raise ValueError("Модель вернула неполный пакет. Повторите проверку.")
        for item, result in zip(batch, predictions):
            item.update(label=int(result["is_toxic"]), probability=result["probability"])
        progress(f"Проверено {start + len(batch)} из {len(records)}")
    return data


def work_area(root):
    rect = wintypes.RECT()
    if hasattr(ctypes, "windll") and ctypes.windll.user32.SystemParametersInfoW(
        48, 0, ctypes.byref(rect), 0
    ):
        return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


class ResultsTable(ctk.CTkFrame):
    """Таблица с неподвижной шапкой и прокруткой только области строк."""

    def __init__(self, parent, records, open_record, scale):
        super().__init__(parent, fg_color="white", corner_radius=0)
        self.records = records
        self.open_record = open_record
        self.scale = scale
        self.selected = None
        self.hover = None
        self.top = 0
        self.header_height = self.px(34)
        self.line = self.px(42)
        self.count = 1
        self._render_width = 0
        self._rendered_count = -1

        self.font = Font(self, family="Segoe UI", size=-self.px(14))
        self.bold = Font(self, family="Segoe UI", size=-self.px(13), weight="bold")

        # Шапка и тело — отдельные Canvas. Прокручивается только тело.
        self.header_canvas = Canvas(
            self, background="#EDF3FC", highlightthickness=0,
            height=self.header_height, bd=0
        )
        self.header_canvas.grid(row=0, column=0, sticky="ew")

        self.body = Canvas(
            self, background="white", highlightthickness=0,
            bd=0, yscrollincrement=self.line
        )
        self.body.grid(row=1, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.scroll = ctk.CTkScrollbar(
            parent, command=self.scroll_to, width=12,
            fg_color="white", button_color="#BDCBE3",
            button_hover_color="#859DC7"
        )
        self.body.configure(yscrollcommand=self._scroll_changed)

        self.body.bind("<Configure>", self._body_configure)
        self.body.bind("<Button-1>", self.click)
        self.body.bind("<Double-Button-1>", self.activate)
        self.body.bind("<Return>", self.activate)
        self.body.bind("<MouseWheel>", self.wheel)
        self.body.bind("<Motion>", self.highlight)
        self.body.bind("<Leave>", self.highlight)
        for key in ("Up", "Down", "Home", "End", "Prior", "Next"):
            self.body.bind(f"<{key}>", self.navigate)

        self.bind("<Configure>", self._frame_configure)

    def px(self, n):
        return round(n * self.scale)

    def _frame_configure(self, event):
        if event.widget is self:
            self.after_idle(self.draw)

    def _body_configure(self, event):
        if event.width != self._render_width:
            self.after_idle(self.draw)

    def _scroll_changed(self, first, last):
        self.scroll.set(first, last)
        self.top = int(self.body.canvasy(0) // max(1, self.line))

    def reset(self):
        self.selected = self.hover = None
        self.top = 0
        self.body.yview_moveto(0)
        self.draw()

    def index_at(self, event):
        index = int(self.body.canvasy(event.y) // max(1, self.line))
        return index if 0 <= index < len(self.records) else None

    def _row_color(self, index):
        if index == self.selected:
            return "#DFEAFF"
        if index == self.hover:
            return "#EFF5FF"
        return "#F7F9FD" if index % 2 else "white"

    def _update_row(self, index):
        if index is not None and 0 <= index < len(self.records):
            self.body.itemconfigure(f"row-bg-{index}", fill=self._row_color(index))
            marker = f"row-marker-{index}"
            self.body.itemconfigure(
                marker, state="normal" if index == self.selected else "hidden"
            )

    def click(self, event):
        self.body.focus_set()
        previous = self.selected
        self.selected = self.index_at(event)
        self._update_row(previous)
        self._update_row(self.selected)

    def activate(self, event):
        index = self.selected if event.keysym == "Return" else self.index_at(event)
        if index is not None:
            self.open_record(index)

    def highlight(self, event):
        index = None if event.type == EventType.Leave else self.index_at(event)
        if self.hover == index:
            return
        previous = self.hover
        self.hover = index
        self._update_row(previous)
        self._update_row(index)

    def navigate(self, event):
        if not self.records:
            return
        current_top = int(self.body.canvasy(0) // max(1, self.line))
        i = self.selected if self.selected is not None else current_top - 1
        target = dict(
            Up=i - 1, Down=i + 1, Home=0, End=len(self.records) - 1,
            Prior=i - self.count, Next=i + self.count
        )[event.keysym]
        previous = self.selected
        self.selected = max(0, min(len(self.records) - 1, target))
        self._update_row(previous)
        self._update_row(self.selected)
        self.see(self.selected)

    def see(self, index):
        if not self.records:
            return
        self.draw_if_needed()
        top = int(self.body.canvasy(0) // max(1, self.line))
        if index < top:
            self.body.yview_moveto(index / max(1, len(self.records)))
        elif index >= top + self.count:
            target_top = max(0, index - self.count + 1)
            self.body.yview_moveto(target_top / max(1, len(self.records)))

    def draw_if_needed(self):
        if (self._render_width != self.body.winfo_width()
                or self._rendered_count != len(self.records)):
            self.draw()

    def wheel(self, event):
        if event.delta:
            self.body.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def scroll_to(self, action, amount, unit=None):
        self.hover = None
        if action == "moveto":
            self.body.yview_moveto(float(amount))
        else:
            self.body.yview_scroll(int(amount), unit or "units")
        return "break"

    def shorten(self, value, width):
        value = " ".join(value[:300].split())
        if len(value) <= 300 and self.font.measure(value) <= width:
            return value
        lo, hi = 0, len(value)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.font.measure(value[:mid] + "…") <= width:
                lo = mid
            else:
                hi = mid - 1
        return value[:lo] + "…"

    def draw(self, event=None):
        if not self.winfo_exists():
            return
        w = max(1, self.body.winfo_width())
        h = max(1, self.body.winfo_height())
        if w <= 1:
            return

        p = self.px
        self.header_height = p(34)
        self.line = p(42 if h > p(200) else 32)
        self.count = max(1, h // max(1, self.line))
        self._render_width = w
        self._rendered_count = len(self.records)

        self.header_canvas.configure(height=self.header_height, width=w)
        self.header_canvas.delete("all")
        self.body.delete("all")

        compact = w < p(720)
        score = w - p(118 if compact else 167)
        tag = score - p(140)
        comment = p(110)

        self.header_canvas.create_rectangle(
            0, 0, w, self.header_height, fill="#EDF3FC", outline=""
        )
        for x, name in (
            (p(14), "Источник"), (comment, "Комментарий"),
            (tag, "Класс"), (score, "Вероятность")
        ):
            self.header_canvas.create_text(
                x, self.header_height // 2, text=name,
                anchor="w", fill=MUTED, font=self.bold
            )

        if not self.records:
            self.body.create_text(
                w // 2, h // 2, text="Здесь появятся результаты проверки",
                anchor="center", fill=MUTED, font=self.bold
            )
            self.body.configure(scrollregion=(0, 0, w, h))
            self.scroll.set(0, 1)
            return

        for i, record in enumerate(self.records):
            y = i * self.line
            self.body.create_rectangle(
                0, y, w, y + self.line, fill=self._row_color(i),
                outline="", tags=(f"row-bg-{i}",)
            )
            self.body.create_rectangle(
                0, y, p(3), y + self.line, fill=BLUE, outline="",
                tags=(f"row-marker-{i}",)
            )
            if i != self.selected:
                self.body.itemconfigure(f"row-marker-{i}", state="hidden")

            mid = y + self.line // 2

            def row_text(x, value, color=MUTED, anchor="w", font=None):
                self.body.create_text(
                    x, mid, text=value, anchor=anchor,
                    fill=color, font=font or self.bold
                )

            row_text(p(14), record["source_row"] or "Вручную", font=self.font)
            row_text(
                comment, self.shorten(record["text"], tag - comment - p(16)),
                INK, font=self.font
            )
            toxic = record["label"]
            color = RED if toxic else GREEN
            shade = "#FDE6EA" if toxic else "#DBF6EB"
            self.body.create_line(
                tag + p(12), mid, tag + p(105), mid,
                width=p(24), capstyle="round", fill=shade
            )
            row_text(tag + p(58), "Токсичный" if toxic else "Нетоксичный",
                     color, "center")
            probability = record["probability"]
            if not compact:
                self.body.create_line(
                    score, mid, score + p(78), mid,
                    width=p(5), capstyle="round", fill="#DFE6F1"
                )
                if probability:
                    self.body.create_line(
                        score, mid, score + p(78 * probability), mid,
                        width=p(5), capstyle="round",
                        fill="#E25469" if toxic else "#20AB82"
                    )
            row_text(w - p(14), percent(probability), INK, "e")

        self.body.configure(
            scrollregion=(0, 0, w, max(h, len(self.records) * self.line))
        )
        self.body.yview_moveto(min(1.0, self.top / max(1, len(self.records))))


def run():
    ctk.set_appearance_mode("light")
    root = ctk.CTk(fg_color=BG)
    root.title("Toxic • Модерация комментариев")
    scale = root._get_window_scaling()
    width = min(1060, int(root.winfo_screenwidth() / scale) - 40)
    height = min(760, int(root.winfo_screenheight() / scale) - 100)
    root.minsize(min(640, width), min(430, height))
    root.geometry(f"{width}x{height}+20+20")
    root.columnconfigure(1, weight=1)
    root.rowconfigure(2, weight=1)
    events = queue.Queue()
    history = []
    source = None
    skipped = toxic = 0
    busy = None
    ready = False

    def label(parent, text, size=13, color=INK, bold=False):
        return ctk.CTkLabel(parent, text=text, text_color=color, anchor="w",
                            font=("Segoe UI", size, "bold" if bold else "normal"))

    def button(parent, title, action, primary=False):
        return ctk.CTkButton(
            parent, text=title, command=action, width=92, height=34,
            font=("Segoe UI", 13, "bold"), corner_radius=8,
            fg_color=BLUE if primary else "#E7EEFA",
            hover_color="#1745AB" if primary else "#D7E4FB",
            text_color="white" if primary else INK,
        )

    def refresh():
        for widget in (check, opening):
            widget.configure(state="normal" if ready and not busy else "disabled")
        export.configure(state="normal" if history and not busy else "disabled")
        reset.configure(state="disabled" if busy else "normal")
        entry.configure(state="disabled" if busy in ("single", "file") else "normal")
        counters.configure(text=f"Всего  {len(history)}     Токсичных  {toxic}     "
                                f"Нетоксичных  {len(history)-toxic}     Пропущено  {skipped}")

    def start(kind, action, message):
        nonlocal busy
        if busy:
            return
        busy = kind
        status.configure(text=message, text_color=MUTED)
        refresh()

        def worker():
            try:
                events.put(("done", action()))
            except Exception as error:
                events.put(("error", str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def progress(text):
        events.put(("progress", text))

    def load(archive=None):
        retry.grid_remove()
        select.grid_remove()
        indicator.configure(text="Подготовка RuBERT 9.0…", text_color=MUTED)

        def prepare():
            def report(done, total):
                if total:
                    progress(f"Загрузка модели  {done / total:.0%}")
            ensure_model(archive=archive, progress_callback=report)
            _load()

        start("model", prepare, "Проверка модели…")

    def archive_dialog():
        path = filedialog.askopenfilename(filetypes=[("Архив модели", "*.zip")])
        if path:
            load(path)

    def check_comment():
        if busy or not ready:
            return
        text = entry.get("1.0", "end-1c")
        answer.configure(text="")
        if not text.strip():
            status.configure(text="Введите комментарий для проверки.", text_color=RED)
            return
        start("single", lambda: (text, predict(text)), "Проверка комментария…")

    def open_file():
        path = filedialog.askopenfilename(filetypes=[("Комментарии", "*.txt *.csv *.xlsx")])
        if not path:
            return
        if history and not messagebox.askyesno("Новая проверка", "Заменить текущую историю результатами файла?"):
            return
        answer.configure(text="")
        start("file", lambda: (Path(path), classify_file(path, progress)), "Чтение файла…")

    def save():
        name = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if not name:
            return
        try:
            path = destination(name, source)
            replace = path.exists()
        except (ValueError, OSError, RuntimeError, ExportError) as error:
            messagebox.showerror("Экспорт", str(error))
            return
        if replace and not messagebox.askyesno("Замена файла", f"Заменить файл {path}?"):
            return
        records = history.copy()
        start("export", lambda: export_results(records, path, source=source, overwrite=replace),
              "Сохранение Excel…")

    def clear():
        nonlocal skipped, toxic, source
        history.clear()
        source = None
        skipped = toxic = 0
        table.reset()
        entry.delete("1.0", "end")
        answer.configure(text="")
        status.configure(text="История очищена.", text_color=MUTED)
        refresh()

    def details(row):
        window = ctk.CTkToplevel(root)
        window.title("Комментарий • Ctrl+C для копирования")
        window.geometry("520x320")
        box = ctk.CTkTextbox(window, wrap="word", font=("Segoe UI", 15))
        box.pack(expand=True, fill="both", padx=12, pady=12)
        box.insert("1.0", history[int(row)]["text"])
        box.configure(state="disabled")
        window.transient(root)
        box.focus_set()

    def append(record):
        nonlocal toxic
        positive = record["label"]
        toxic += positive
        history.append(record)

    def complete(kind, data):
        nonlocal ready, source, skipped
        if kind == "model":
            ready = True
            indicator.configure(text="●  RuBERT 9.0 готова", text_color=GREEN)
            return "Для файла выберите TXT, CSV или XLSX."
        if kind == "export":
            return f"Сохранено • {short_name(data)}"
        if kind == "file":
            path, result = data
            clear()
            source = path
            skipped = result["skipped"]
            for record in result["records"]:
                append(record)
            table.reset()
            return f"Обработан файл • {short_name(path)}"
        text, result = data
        positive = result["is_toxic"]
        probability = result["probability"]
        append(dict(text=text, label=int(positive), probability=probability, source_row=None))
        table.see(len(history)-1)
        title = "Токсичный" if positive else "Нетоксичный"
        answer.configure(text=f"{title}   •   {percent(probability)}", text_color=RED if positive else GREEN)
        return "Показана вероятность токсичности. Порог классификации — 40 %."

    def short_name(path):
        return path.name if len(path.name) <= 48 else path.name[:32] + "…" + path.name[-12:]

    def poll():
        nonlocal busy
        try:
            while True:
                event, data = events.get_nowait()
                if event == "progress":
                    status.configure(text=data)
                    continue
                kind, busy = busy, None
                refresh()
                if event == "error":
                    if kind == "model":
                        indicator.configure(text="Модель недоступна", text_color=RED)
                        retry.grid()
                        select.grid()
                    status.configure(text="Операция не выполнена.", text_color=RED)
                    messagebox.showerror("Ошибка", data)
                else:
                    status.configure(text=complete(kind, data), text_color=MUTED)
                refresh()
        except queue.Empty:
            pass
        root.after(60, poll)

    def close():
        if busy == "export":
            messagebox.showinfo("Экспорт", "Дождитесь окончания записи файла.")
        elif messagebox.askyesno("Выход", "Закрыть приложение? Несохранённая история будет потеряна."):
            root.destroy()

    # Название и кнопки находятся прямо на фоне рабочей области.
    logo = label(root, "◈  TOXIC", 23, BLUE, True)
    logo.grid(row=0, column=0, padx=(21, 16), pady=12)
    heading = label(root, "Проверка комментариев", 19, INK, True)
    heading.grid(row=0, column=1, sticky="ew")
    normal = None
    drag = [0, 0]

    def minimize():
        # Temporarily restore the native window while minimizing.
        root.overrideredirect(False)
        root.iconify()

    def restore(event):
        if event.widget is root and root.state() == "normal" and not root.overrideredirect():
            def finish_restore():
                root.overrideredirect(True)
                root.after_idle(lambda: apply_taskbar_style(root))
            root.after_idle(finish_restore)

    def maximize():
        nonlocal normal
        if normal:
            root.geometry(normal)
            normal = None
            expand.configure(text="□")
        else:
            normal = root.geometry()
            x, y, w, h = work_area(root)
            factor = root._get_window_scaling()
            root.geometry(f"{int(w/factor)}x{int(h/factor)}+{x}+{y}")
            expand.configure(text="❐")

    def grab(event):
        drag[:] = event.x_root - root.winfo_x(), event.y_root - root.winfo_y()

    def move(event):
        if not normal:
            x, y = event.x_root - drag[0], event.y_root - drag[1]
            root.geometry(f"+{max(0, x)}+{max(0, y)}")

    for item in (heading, logo):
        item.bind("<Button-1>", grab)
        item.bind("<B1-Motion>", move)
        item.bind("<Double-Button-1>", lambda event: maximize())

    for col, (symbol, action) in enumerate([("—", minimize), ("□", maximize), ("×", close)], 2):
        control = ctk.CTkButton(root, text=symbol, width=40, height=32, command=action,
                                fg_color=BG, text_color=INK, font=("Segoe UI", 18),
                                hover_color="#FFDBE0" if action == close else "#DFE8F8")
        control.grid(row=0, column=col, padx=(0, 12 if col == 4 else 0))
        if action == maximize:
            expand = control

    def card(row):
        frame = ctk.CTkFrame(root, fg_color="white", corner_radius=14)
        frame.grid(row=row, column=0, columnspan=5, sticky="nsew", padx=18, pady=(0, 10))
        return frame

    input_card = card(1)
    input_card.columnconfigure(4, weight=1)
    label(input_card, "Текст для анализа", 15, INK, True).grid(
        row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(7, 3))
    answer = label(input_card, "", 14, INK, True)
    answer.grid(row=0, column=2, columnspan=3, sticky="e", padx=16)
    entry = ctk.CTkTextbox(input_card, height=78, wrap="word", fg_color="#F7F9FD",
                           border_color="#DCE5F5", border_width=1, font=("Segoe UI", 15))
    entry.grid(row=1, column=0, columnspan=5, sticky="ew", padx=15)
    check = button(input_card, "Проверить", check_comment, True)
    opening = button(input_card, "Открыть файл", open_file)
    export = button(input_card, "Экспорт в Excel", save)
    reset = button(input_card, "Очистить", clear)
    for i, widget in enumerate((check, opening, export, reset)):
        widget.grid(row=2, column=i, padx=(15 if not i else 8, 0), pady=12)

    def edited(event):
        if event.widget.edit_modified():
            answer.configure(text="")
            event.widget.edit_modified(False)

    entry.bind("<<Modified>>", edited)
    entry.bind("<Control-Return>", lambda event: (check.invoke(), "break")[1])
    results = card(2)
    results.columnconfigure(0, weight=1)
    results.rowconfigure(1, weight=1)
    counters = label(results, "", 13, INK, True)
    counters.grid(row=0, column=0, sticky="w", padx=16, pady=6)
    table = ResultsTable(results, history, details, scale)
    table.grid(row=1, column=0, sticky="nsew", padx=14)
    table.scroll.grid(row=1, column=1, sticky="ns", padx=(0, 6))
    table.reset()
    hint = label(results, "Двойной щелчок или Enter открывает полный текст", 12, MUTED)
    hint.grid(
        row=2, column=0, sticky="w", padx=16, pady=3)
    indicator = label(root, "", 12, GREEN, True)
    indicator.grid(row=3, column=0, sticky="w", padx=(20, 10), pady=(0, 9))
    status = label(root, "", 12, MUTED)
    status.configure(width=1)
    status.grid(row=3, column=1, columnspan=3, sticky="ew", pady=(0, 9))
    retry = button(root, "Повторить загрузку", load)
    select = button(root, "Выбрать архив", archive_dialog)
    retry.grid(row=4, column=0, padx=12, pady=(0, 10))
    select.grid(row=4, column=1, sticky="w", pady=(0, 10))
    grip = ttk.Sizegrip(root)
    grip.grid(row=3, column=4, sticky="se")

    def resize(event):
        if not normal:
            factor = root._get_window_scaling()
            w = max(1, int((event.x_root-root.winfo_rootx())/factor))
            h = max(1, int((event.y_root-root.winfo_rooty())/factor))
            root.geometry(f"{w}x{h}")
        return "break"

    grip.bind("<B1-Motion>", resize)
    compact = None

    def adapt(event):
        nonlocal compact
        if event.widget is not root:
            return
        small = event.height / root._get_window_scaling() < 560
        if compact != small:
            compact = small
            entry.configure(height=44 if small else 78)
            if small:
                hint.grid_remove()
            else:
                hint.grid()

    root.bind("<Configure>", adapt, add="+")
    root.bind("<Map>", restore, add="+")
    root.protocol("WM_DELETE_WINDOW", close)

    root.overrideredirect(True)
    root.after_idle(lambda: apply_taskbar_style(root))
    load()
    poll()
    root.mainloop()


if __name__ == "__main__":
    run()
