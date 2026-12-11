# Курсовой проект: влияние обогащения данных на качество и устойчивость моделей

## Цель

Сравниваем, как реальные и синтетические добавки меняют качество на отложенных данных. Для RuReviews определяем тональность отзыва, для KAIST / QuickBrowser находим линейный штрихкод на фотографии. В каждом малом эксперименте сравниваем исходные данные, ручное пополнение, синтетическое пополнение и их сочетание. На полном объёме сравниваем исходное обучение с добавлением всей синтетики.

## Материалы экспериментов

Скрипты сохраняют метрики, результаты пяти фолдов и графики в `reports/experiments/`. Отчёт, протокол и архивы данных входят в комплект материалов команды.

## Структура проекта

```text
.
├── README.md
├── docs/
├── notebooks/
├── reports/
├── data/
├── src/
├── pyproject.toml
└── uv.lock
```

Каталог `data/` и файлы `*.csv` исключены из Git. Исходный CSV должен находиться локально по указанному пути; в репозиторий он не добавляется.

## Воспроизведение экспериментов

Проверено на macOS arm64 с Python 3.14.6. Для обучения использованы scikit-learn, NumPy и OpenCV. Для оценки синтетики — PyTorch, pytorch-fid и umap-learn. Точные версии указаны в `requirements-coursework.txt`.

Получите у участников проекта два архива данных и распакуйте их в корень проекта с сохранением структуры `data/`. Архив изображений уже содержит `data/sources/barcode_bb.zip`. Его внутренние фотографии скрипты читают напрямую. Файлы в `docs/eda_barcodes/tables/` нужны для восстановления исходных списков изображений.

```sh
uv venv --python 3.14 data/.course_venv
uv pip sync --python data/.course_venv/bin/python requirements-coursework.txt
source data/.course_venv/bin/activate
python src/review_experiments.py
python src/barcode_experiments.py
python src/corpus_quality.py text
TORCH_HOME="$PWD/data/.torch" python src/corpus_quality.py image
python src/experiment_summary.py
```

Расчёт FID при первом запуске загружает стандартные веса Inception для извлечения признаков. Обучаемые модели получают параметры с нуля. Веса итоговых моделей и списки разбиений сохраняются в `data/models/` и `data/*_splits.json`. Корневые каталоги `data/` и `materials/` исключены из Git.

Синтетику можно воспроизвести в новых каталогах и сопоставить с манифестами в архивах.

```sh
python src/review_synthesis.py --reference data/women-clothing-accessories.3-class.balanced.csv \
  --output data/synthetic/rureviews/rebuild --per-class 30000 --seed 20261209
python src/barcode_synthesis.py --output data/synthetic/barcodes/rebuild --count 3200 --seed 20261209
```

## Исходный разведочный анализ RuReviews

- Python `>=3.12`; проверено на Python `3.12.4`.
- Управление зависимостями: [uv](https://docs.astral.sh/uv/).
- Основные библиотеки: pandas 3.1.0, numpy 2.5.4, matplotlib 3.11.2, seaborn 0.13.2, scipy 1.18.1, scikit-learn 1.9.1.
- Jupyter: jupyterlab 4.6.4, ipykernel 7.4.0, nbconvert 7.17.2, nbformat 5.11.1.
- Параметры зафиксированы в `pyproject.toml` и `uv.lock`; точные версии выполнения — в `reports/environment.txt`.

Из корня проекта:

```powershell
uv sync --locked
```

Проверить наличие файла `data/women-clothing-accessories.3-class.balanced.csv`, затем открыть ноутбук:

```powershell
uv run jupyter lab
```

Открыть `notebooks/01_rureviews_eda.ipynb`, выбрать kernel `Python 3 (uv)` / `python3` и выполнить все ячейки сверху вниз.

Альтернативный воспроизводимый запуск без JupyterLab:

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_rureviews_eda.ipynb --ExecutePreprocessor.timeout=900 --ExecutePreprocessor.kernel_name=python3
```

Команда перезаписывает outputs ноутбука и обновляет `reports/eda_metrics.json`, `reports/environment.txt` и графики в `reports/figures/`.
