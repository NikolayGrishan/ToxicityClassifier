import tkinter as tk
from tkinter import ttk

from src.ml.predict import predict


def run():
    root = tk.Tk()
    root.title("Toxic — модерация комментариев")
    panel = ttk.Frame(root, padding=20)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="Комментарий").pack(anchor="w")
    field = tk.Text(panel, width=60, height=7, wrap="word")
    field.pack(fill="both", expand=True, pady=10)
    status = tk.StringVar(value="Введите комментарий и нажмите «Проверить».")

    def check():
        try:
            result = predict(field.get("1.0", "end-1c"))
        except (ValueError, NotImplementedError, FileNotFoundError) as error:
            status.set(str(error))
            return
        label = "Токсичный" if result["is_toxic"] else "Нетоксичный"
        status.set(f"{label}. Вероятность токсичности {result['probability']:.1%}")

    ttk.Button(panel, text="Проверить", command=check).pack(anchor="w")
    ttk.Label(panel, textvariable=status, wraplength=430).pack(anchor="w", pady=10)
    field.focus_set()
    root.mainloop()
