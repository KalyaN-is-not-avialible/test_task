# Обнаружение дефектов на сборочных деталях по RGB и глубине

Прототип ML-пайплайна для поиска дефектов по двум модальностям — цветному
изображению и карте глубины. Сравниваются две модели на одном backbone
YOLO11s: чистый RGB-baseline и RGB-D early fusion (4-канальный вход).

Схема решения:

![Схема пайплайна](pipeline.png)

## Датасет и источник глубины

Использован
[**MVTec 3D-AD**](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad)
(CC BY-NC-SA 4.0, нужна бесплатная регистрация на сайте MVTec). Каждое
изображение в датасете поставляется с **настоящим облаком точек (x, y, z) от
промышленного 3D-сканера** и масками дефектов.

**Глубина не генерировалась моделью (DPT / MiDaS)** — берётся как z-канал из
исходного TIFF-облака точек, проходит перцентильное обрезание [1 %, 99 %] (по
статистикам train, без утечки в val/test) и сохраняется как uint16 PNG.

Использовано 3 категории — `cable_gland`, `cookie`, `dowel` — по 4 типа
дефектов в каждой. Всего 12 классов и 294 примера с дефектами.

## Запуск

### Установка

```bash
git clone <this-repo>.git
cd defect-detection-rgbd

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Загрузка данных

После регистрации на сайте MVTec — скачать 3 категории и распаковать:

```bash
mkdir -p data/extracted
tar -xf data/cable_gland.tar.xz -C data/extracted/
tar -xf data/cookie.tar.xz      -C data/extracted/
tar -xf data/dowel.tar.xz       -C data/extracted/
```

### Все три этапа

```bash
# 1. Подготовка данных: MVTec → YOLO-формат + карты глубины
python 01_data_preparation.py

# 2. Обучение Phase 1 (RGB) и Phase 2 (RGB-D)
jupyter notebook 02_train_model.ipynb   # Run All

# 3. Оценка на тестовой выборке + визуализации
jupyter notebook 03_evaluate.ipynb      # Run All
```

Для быстрой проверки кода (~5 мин на CPU) — установить `SMOKE_TEST = True` в
первой ячейке `02_train_model.ipynb`.

## Результаты

Тестовая выборка: 44 примера, 12 классов дефектов.

| Метрика | RGB | RGB-D early fusion | Δ отн |
|---|---|---|---|
| **mAP@0.5** | 0.537 | **0.656** | **+22.2 %** |
| **mAP@0.5:0.95** | 0.325 | **0.379** | +16.6 % |
| Precision | 0.449 | **0.600** | +33.7 % |
| Recall | 0.587 | **0.649** | +10.5 % |
| **F1 (среднее)** | 0.509 | **0.623** | +22.5 % |

Сводка — [`runs/eval/summary_test.json`](runs/eval/summary_test.json),
AP по классам — [`runs/eval/per_class_ap.csv`](runs/eval/per_class_ap.csv).

### Примеры предсказаний

12 случайных тестовых примеров — исходный кадр · разметка · предсказание RGB ·
предсказание RGB-D:

![сравнительные предсказания](examples/eval/predictions_side_by_side.png)

### AP@0.5 по классам

![AP по классам](examples/eval/per_class_ap50.png)

### Матрицы ошибок

![матрицы ошибок](examples/eval/confusion_matrix_compare.png)

## Железо и время

| | |
|---|---|
| Процессор | Intel Core i5-8257U, 4 ядра, 1.4 ГГц |
| Память | 8 ГБ |
| GPU / ускоритель | **нет** — обучение и оценка только на CPU |
| Стек | Python 3.11.5, torch 2.2.2, ultralytics 8.4.48 |

| Этап | Время |
|---|---|
| Подготовка данных | ~1 мин |
| Обучение Phase 1 (RGB, до 80 эпох с patience=15) | **130 мин** (досрочная остановка на 40-й эпохе) |
| Обучение Phase 2 (RGB-D early fusion) | **245 мин** (досрочная остановка на 73-й эпохе) |
| Оценка на тесте + визуализации | ~10 мин |
| **Итого** | **~6.5 часов** на CPU |
