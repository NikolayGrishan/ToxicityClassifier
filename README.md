# ToxicityClassifier

Настольное приложение для модерации русскоязычных комментариев. Его цель — помочь модератору находить потенциально токсичные сообщения для ручной проверки.

Для классификации нужен локальный файл модели. Данные и обученные модели в Git не входят. Текст обрабатывается локально.

## Выбор модели

Интерфейс Tkinter использует логистическую регрессию. Для проверки через Python доступен также [RuBERT 9.0](docs/rubert.md) с автоматической загрузкой весов при первом вызове. Для него не нужны обучающие CSV или видеокарта.

[Сравнение моделей на валидационной выборке](docs/rubert.md#результаты) включает точность, полноту и F1.

[Итоговая оценка на тестовой выборке](reports/evaluation.md) и [ноутбук с расчётами](notebooks/04_evaluation.ipynb).

## Запуск в Windows

Для Windows используйте Python 3.14 с Tkinter. Установите зависимости в виртуальное окружение.

~~~powershell
git clone --branch v0.9.0-rc.1 https://github.com/NikolayGrishan/ToxicityClassifier.git
cd ToxicityClassifier
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
~~~

Без модели при проверке появится сообщение об отсутствии файла. Для обучения на подготовленных train.csv и validation.csv из data/processed/ выполните команду ниже. Повторный запуск заменит модели и отчёты в выбранной папке.

~~~powershell
.\.venv\Scripts\python.exe -m src.ml.train --output models
~~~

По умолчанию приложение использует models/classifier.joblib. Переменная окружения TOXIC_MODEL позволяет выбрать другой локальный файл. Загружайте только доверенные модели. Перезапустите приложение после замены файла. В validation_metrics.csv сохраняются результаты настройки при пороге 0,5, в thresholds.csv — сравнение порогов. Файл `regularization.csv` содержит результаты уточнения параметра C при выбранном пороге.

## Устройство приложения

| Компонент | Назначение |
|---|---|
| [main.py](main.py) | Запуск приложения |
| [src/app/gui.py](src/app/gui.py) | Окно Tkinter, ввод комментария и вывод результата |
| [src/ml/predict.py](src/ml/predict.py) | Проверка входного текста и формат ответа классификатора |
| [tests](tests) | Автоматические проверки |

[Форматы данных и методика оценки](docs/classification.md) описывают, как интерпретировать классы и сравнивать модели.

## Проверка установки

Из корня проекта запустите тесты стандартной библиотекой Python.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -v
~~~

Для тестов загрузчика установите зависимости из requirements.txt. Тесты проверяют обработку пустого ввода, формат CSV и отсутствие пересечений выборок на временных данных.

## Среда для анализа данных

Дополнительные зависимости для работы с таблицами, экспериментами и графиками перечислены в [requirements.txt](requirements.txt).

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter-lab.exe
~~~
