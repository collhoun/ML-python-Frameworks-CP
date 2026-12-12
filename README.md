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

## RuReviews · эксперимент со смесью из 20 000 отзывов

Методика генерации, критерии blind-проверки, обучение и ограничения описаны в [документации RuReviews](docs/rureviews_synthetic.md). Текущий объём 20 000 согласован с преподавателем по сообщению участника команды. Сравнены все четыре состава на малом и полном масштабе. Оценки синтетики выполнены одним проверяющим Codex. Согласие двух участников относится к ручной разметке Ozon.

Партия содержит 9 000 отзывов с синонимической заменой, 9 000 с обратным переводом и 2 000 от Qwen. Метки тональности берутся из исходных обучающих примеров. Производные отзывы участвуют в обучении только в тех фолдах, где разрешён исходник. На отложенном тесте из 16 928 реальных отзывов macro-F1 составил 0,7407 для базы и 0,7416 с синтетикой. Парный 95%-й интервал разницы включает ноль.

В [результатах](reports/rureviews_mix_20k/results.json) есть метрики 12 вариантов, в том числе четыре состава на двух масштабах и сравнение методов при равной добавке. См. также [слепую проверку](reports/rureviews_mix_20k/audit_summary.json), [кривые обучения](reports/rureviews_mix_20k/learning_curves.png) и [t-SNE](reports/rureviews_mix_20k/corpus_tsne.png).

Для воспроизведения положите исходный CSV по указанному выше пути. У участников проекта возьмите два файла и поместите их в `data/rureviews_synthetic/`: `rureviews_mix.zip` (архив генерации) и `ozon_annotated.jsonl` (согласованная разметка Ozon с полями `source_id`, `review`, `sentiment`).

```powershell
uv run --locked python -m src.rureviews_synthetic prepare
uv run --locked python -m src.rureviews_mix_experiment --archive data/rureviews_synthetic/rureviews_mix.zip --audit-labels reports/rureviews_mix_20k/audit_labels.json --output data/rureviews_synthetic/mix20k_experiment
```

Команда сохраняет метрики, разбиения, предсказания, графики и обученные модели. Для новой генерации соберите входной архив командой `uv run --locked python -m src.rureviews_synthetic bundle` и откройте [ноутбук Colab](notebooks/05_rureviews_mix_20k_colab.ipynb). Режим `pilot` проверяет 90 примеров, режим `full` создаёт партию из 20 000.

## Ранние эксперименты с текстовой аугментацией RuReviews

Подготовить разбиение и проверить локальный метод удаления слов. Команды выполняются из корня проекта.

```powershell
uv run --locked python -m src.rureviews_synthetic prepare
uv run --locked python -m src.rureviews_synthetic generate --method deletion --fold 0 --per-class 10
```

Доступны шесть независимых групп: `synonym`, `back_translation`, `insertion`, `deletion`, `replacement` и `llm`. Для синонимов и контекстной замены требуется RuWordNet. Для перевода, вставки, контекстной замены и ЛЛМ дополнительно нужен PyTorch. В Colab он уже есть в GPU-среде. Локальные зависимости аугментации устанавливаются поверх базового окружения:

```powershell
uv pip install -r requirements-rureviews.txt
uv run --no-sync python -m ruwordnet download
uv run --no-sync python -m src.rureviews_synthetic generate --method synonym --fold 0 --per-class 10
```

`prepare` сохраняет разбиение и контрольные суммы в `data/rureviews_synthetic/`. Перед разбиением восстанавливаются исправимые тексты, удаляются записи с пустым нормализованным текстом и группы с конфликтующими метками. От каждой оставшейся группы одинаковых текстов сохраняется один оригинал. Значения фолда от 0 до 4 обозначают валидационные части, −1 обозначает отложенный тест.

Каждая команда `generate` пишет отдельный SQLite-чекпоинт и JSON-сводку для метода и фолда. Её можно повторить с большей квотой. Код 2 означает, что кандидаты исчерпаны и сохранён частичный результат. Параметр `--rounds` позволяет сделать ещё один детерминированный проход по тем же источникам. Команда без `--fold` использует весь набор разработки.

После генерации на всех пяти фолдах `evaluate` сравнивает методы при общей достижимой квоте для всех классов и фолдов. Параметр `--methods` позволяет проверить подмножество методов. `audit` формирует слепую выборку для аннотаторов и отдельный ключ с методами, ожидаемыми метками и исходными текстами.

```powershell
uv run --locked python -m src.rureviews_synthetic audit --fold 0 --per-class 20
uv run --locked python -m src.rureviews_synthetic evaluate --per-class 1000
```

Для пилота по первому фолду с 30 новыми отзывами на метод используйте `evaluate --fold 0 --methods synonym deletion llm --per-class 10`. Результаты и предсказания сохраняются отдельно от результатов пятифолдовой кросс-валидации.

Для малого эксперимента подготовьте `data/rureviews_synthetic/ozon_annotated.jsonl` с полями `source_id`, `review` и `sentiment`, затем запустите `uv run --no-sync python -m src.rureviews_low_data`. Команда сравнивает четыре варианта обогащения на пяти сбалансированных выборках по 600 исходных отзывов. Для каждой выборки число синтетических отзывов каждого класса совпадает с числом пригодных ручных примеров того же класса. Результаты и состав выборок сохраняются в `data/rureviews_synthetic/low-data-fold-0-n600/`.

### Четыре варианта и контроль объёма

Модуль `rureviews_experiment` повторяет схему со слайда 5 на пяти реальных фолдах. Для каждого фолда он берёт 3 000 исходных отзывов из его обучающей части, по 1 000 на класс. Варианты используют один и тот же исходный набор и одну реальную выборку оценки.

| Вариант | Исходные | Ручные | Синтетические | Всего |
|---|---:|---:|---:|---:|
| Без обогащения | 3 000 | 0 | 0 | 3 000 |
| Ручное | 3 000 | 150 | 0 | 3 150 |
| ИИ-обогащение | 3 000 | 0 | 3 000 | 6 000 |
| Совместное | 3 000 | 150 | 3 000 | 6 150 |
| Контроль объёма | 3 000 | 0 | 150 | 3 150 |

Таблица использует текущую ручную выгрузку Ozon после проверки пересечений. Контроль выбирается из полной синтетической партии и повторяет распределение ручной партии по классам. Синтетика создаётся только из исходных обучающих текстов текущего фолда. По умолчанию используется словарная замена. Параметр `--extra` задаёт квоту дополнительного метода на один класс внутри того же общего объёма.

```powershell
uv run --no-sync python -m src.rureviews_experiment
uv run --no-sync python -m src.rureviews_experiment --fold 0 --extra back_translation=10 --device cpu
```

Для обратного перевода нужны PyTorch и зависимости из `requirements-rureviews.txt`. Результаты сохраняются в отдельной папке `data/rureviews_synthetic/enrichment-*` для каждой комбинации объёмов и методов. В `summary.csv` есть macro-F1, его разброс, падение качества на одной и той же пробе с опечатками и среднее время обучения. В `scores.csv` сохранены результаты по фолдам и классам. `inputs.json`, `synthetic_fold_*.jsonl` и `predictions.csv` позволяют проверить состав партий и пересчитать метрики. Пилотная квота 3 000 относится к моделированию на подвыборке. Объём итогового корпуса учитывается отдельно.

Флаг `--holdout` запускает выбранную конфигурацию на отложенном тесте и сохраняет парные 95%-е интервалы разницы macro-F1. Выбирайте конфигурацию по кросс-валидации перед таким запуском.

### Полноразмерный эксперимент RuReviews

В этом отдельном эксперименте квота синтетики равна объёму исходного RuReviews: 90 000 уникальных синтетических отзывов, по 30 000 на класс. Таблица состава корпуса имеет размеры 90 000, 90 150, 180 000, 180 150 и 90 150. Таблица метрик показывает фактические размеры обучения каждого фолда после очистки и разбиения. Для валидации оставляются только оригиналы, а синтетический отзыв следует за исходником, из которого он получен. Пилот на 3 000 исходниках сохраняется как отдельный запуск.

```powershell
uv run --no-sync python -m src.rureviews_experiment --build-corpus --device cpu --batch-size 256
uv run --no-sync python -m src.rureviews_experiment --full --fold 0 --threads 4 --feature-batch-size 2048
```

Для пяти фолдов опустите `--fold 0`. Для итоговой проверки выбранного варианта есть отдельный режим `--full --holdout`. В полноразмерном запуске TF-IDF обучается на реальной части текущего train один раз. Для остальных текстов уже обученный TF-IDF строит разреженные признаки батчами. Все пять логистических регрессий обучаются последовательно и используют одно представление текста. Сохраняются время построения признаков, время обучения и пик памяти процесса. На Windows для записи пика используется библиотека `psutil`, если она установлена.

Для запуска обучения в Colab создайте архив командой `uv run --no-sync python -m src.rureviews_experiment --bundle-full`, затем откройте [ноутбук полноразмерного обучения](notebooks/04_rureviews_full_colab.ipynb) и загрузите архив `data/rureviews_synthetic/rureviews_full_colab.zip`. По умолчанию ноутбук запускает один фолд на CPU с четырьмя потоками и батчем признаков 2 048. Уменьшение батча меняет объём работы за одно преобразование и сохраняет весь датасет. Для инференса Qwen и обратного перевода по-прежнему подходит GPU-ноутбук ниже.

Оба аннотатора заполняют копии `blind_audit.csv`. В столбце `sentiment` указывают `negative`, `neutral` или `positive`, а в `natural` ставят 1 для естественного текста и 0 для неестественного. После согласования расхождений запустите `score-audit first.csv second.csv --resolved resolved.csv` тем же модулем. В `resolved.csv` укажите только спорные `audit_id` и согласованные метки `sentiment`. Команда сохраняет согласие аннотаторов, каппу Коэна, сохранность тональности по классам и результат проверки порогов.

### Запуск ЛЛМ в Google Colab

1. Соберите ZIP с кодом и текущим разбиением: `uv run --locked python -m src.rureviews_synthetic bundle`. Архив содержит тексты исходного RuReviews, включая отложенный тест. Генератор читает тест только для исключения совпадений и передаёт модели только сведения из обучающих примеров.
2. В [Google Colab](https://colab.research.google.com/) откройте **Файл → Загрузить блокнот** и выберите [03_rureviews_colab.ipynb](notebooks/03_rureviews_colab.ipynb). В меню **Среда выполнения → Сменить среду выполнения** выберите **GPU**.
3. Запустите ячейки и загрузите архив `data/rureviews_synthetic/rureviews_colab.zip`. Первый запуск создаёт **10 отзывов на класс** в фолде 0 методом `llm`. Для продолжения измените `PER_CLASS`. Чтобы сохранять чекпоинты между сессиями, задайте в ячейке свой путь `DRIVE_DIR`. Для переноса на ПК скачайте итоговый ZIP и поместите его содержимое в `data/rureviews_synthetic/`.
