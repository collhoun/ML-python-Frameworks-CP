"""Summarize actually saved barcode runs; never substitute planned metrics."""

import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from barcode_experiments import ap


OUT = Path('reports/barcodes')
NAMES = {'base': 'База', 'manual': '+ ручные', 'synthetic': '+ синтетика', 'joint': '+ обе добавки',
         'full_base': 'Вся база', 'full_synthetic': 'Вся база + вся синтетика'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def test_groups(ids):
    directory = Path('docs/eda_barcodes/tables')
    def read(name):
        with (directory / name).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream, delimiter='\t'))
    images = read('images.tsv')
    parents = {row['image_id']: row['image_id'] for row in images}
    def find(i):
        while parents[i] != i:
            i = parents[i]
        return i
    for key in ('name_base', 'pixel_sha256'):
        first = {}
        for row in images:
            name = row['image_id']
            parents[find(name)] = find(first.setdefault(row[key], name))
    for row in read('similar_pairs.tsv'):
        parents[find(row['image_a'])] = find(row['image_b'])
    groups = {}
    for i, name in enumerate(ids):
        groups.setdefault(find(name), []).append(i)
    return [np.array(v) for v in groups.values()]


def main():
    result = load('reports/experiments/image_results.json')
    if not result.get('complete'):
        raise ValueError('The classical experiment has not finished')
    prediction = load('data/image_predictions.json')
    groups = test_groups(prediction['ids'])
    baseline, enriched = [prediction['pred'][k] for k in ('full_base', 'full_synthetic')]
    iou_a, iou_b = [np.array(p['iou']) for p in (baseline, enriched)]
    score_a, score_b = [np.array(p['confidence']) for p in (baseline, enriched)]
    rng = np.random.default_rng(42)
    sampled = []
    for _ in range(1000):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        sampled.append([float((iou_b[indices]-iou_a[indices]).mean()),
                        ap(iou_b[indices], score_b[indices], .5)-ap(iou_a[indices], score_a[indices], .5)])
    sampled = np.array(sampled)
    intervals = {'comparison': 'full_synthetic minus full_base', 'resamples': 1000,
                 'sampling_unit': 'linked image group', 'n_test_groups': len(groups),
                 'mean_iou_delta': float((iou_b-iou_a).mean()),
                 'mean_iou_ci95': np.quantile(sampled[:, 0], [.025, .975]).tolist(),
                 'ap50_delta': ap(iou_b, score_b, .5)-ap(iou_a, score_a, .5),
                 'ap50_ci95': np.quantile(sampled[:, 1], [.025, .975]).tolist(),
                 'limitation': 'Fixed trained models; intervals describe test-group sampling, not training randomness.'}
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile('reports/experiments/image_results.json', OUT/'image_results.json')
    (OUT/'paired_bootstrap.json').write_text(json.dumps(intervals, indent=2), encoding='utf-8')
    keys = list(NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, measure, title, mode in zip(axes, ['ap50', 'ap50', 'mean_iou'],
                                      ['AP50: реальный тест', 'AP50: искажённый тест', 'Средний IoU: реальный тест'],
                                      ['clean', 'noisy', 'clean']):
        values = [result['test'][k][mode][measure] for k in keys]
        ax.bar(np.arange(len(keys)), values, color=['#4169a1','#467d58','#db9547','#8064a2','#4169a1','#db9547'])
        ax.set_xticks(np.arange(len(keys)), [NAMES[k] for k in keys], rotation=45, ha='right', fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
        for i, value in enumerate(values):
            ax.text(i, value+.015, f'{value:.3f}', ha='center', fontsize=9)
    fig.savefig(OUT/'test_comparison.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for key in keys[:4]:
        folds = result['cv'][key]
        curves = np.array([[point['ap50'] for point in f['curve']] for f in folds])
        steps = [point['iteration'] for point in folds[0]['curve']]
        mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        ax.plot(steps, mean, marker='o', label=NAMES[key])
        ax.fill_between(steps, mean-std, mean+std, alpha=.12)
    ax.set(xlabel='Итерации бустинга', ylabel='AP50 на validation', title='Пять фолдов: среднее и стандартное отклонение')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(OUT/'boosting_curves.png', dpi=160)
    plt.close(fig)
    lines = ['# Обучение детекторов штрихкодов', '',
             'Результаты обучения и проверок по состоянию на 13 декабря 2026 года.', '',
             '## Данные и разметка', '',
             'Из исходных 3 200 кадров после удаления двух точных дублей и связанных с test кадров осталось '
             '1 190 в обучающем пуле и 2 000 в независимом тесте. Связанные по имени товара, пикселям и '
             'таблице похожих кадров изображения объединены до разделения. Test не использовался при обучении.', '',
             'У двух аннотаторов по 170 заданий Label Studio. Общих номеров — 169; номера 123/124 '
             'не объединялись без подтверждения идентичности файлов. Взяты 166 согласованных одиночных рамок '
             'с совместимыми пропорциями кадра и IoU ≥ 0,5. Координаты усреднены. HEIC прочитан с учётом EXIF. '
             'Проценты Label Studio преобразуются в нормированные рамки; отдельный YOLO-экспорт второго '
             'аннотатора для этого не нужен.', '',
             'Синтетика: 3 200 сцен, seed 20261209, код `src/barcode_synthesis.py` из develop. '
             'EAN-13 рисуется программно, помещается на искусственную упаковку, затем применяются перспектива, '
             'поворот, фон, освещение, блики и размытие. Маска проходит те же преобразования и задаёт bbox. '
             'Это процедурная генерация. Проверены уникальность всех изображений, границы и соответствие '
             'пиксельных координат меткам YOLO. Сохранён manifest. Эта партия воспроизведена для данного запуска; '
             'наличие старой партии и старых результатов этим не подтверждается.', '',
             '## Выполненный эксперимент: OpenCV + бустинг + Ridge', '',
             'OpenCV предлагает рамки по градиентам и морфологии на изображении 160×160. '
             'HistGradientBoostingRegressor (45 итераций) оценивает IoU, выбирается лучшая рамка; '
             'Ridge корректирует четыре координаты. Обучаются два регрессора. '
             'Во всех малых вариантах база содержит 150 фото, каждая добавка — 166. '
             'Проведены GroupKFold(5), затем отдельное обучение для теста. '
             'Полные варианты используют все 1 190 базовых фото и добавку из 3 200 синтетических.', '',
             '| Состав | Train | AP50 | mAP50–95 | Средний IoU | Recall@0,5 | AP50 с шумом | Обучение, с |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in keys:
        row = result['test'][key]
        c, n = row['clean'], row['noisy']
        lines.append(f"| {NAMES[key]} | {row['n_train']} | {c['ap50']:.4f} | {c['map50_95']:.4f} | {c['mean_iou']:.4f} | {c['recall50']:.4f} | {n['ap50']:.4f} | {row['fit_seconds']:.1f} |")
    lines += ['', '## Кросс-валидация', '', '| Состав | AP50: среднее ± std по пяти фолдам |', '|---|---:|']
    for key in keys[:4]:
        values = [row['clean']['ap50'] for row in result['cv'][key]]
        lines.append(f'| {NAMES[key]} | {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f} |')
    lines += ['', '## Парное сравнение полных вариантов', '',
              f"Синтетика минус база: ΔAP50 = {intervals['ap50_delta']:.4f}, 95% интервал "
              f"[{intervals['ap50_ci95'][0]:.4f}; {intervals['ap50_ci95'][1]:.4f}]. "
              f"Δ среднего IoU = {intervals['mean_iou_delta']:.4f}, интервал "
              f"[{intervals['mean_iou_ci95'][0]:.4f}; {intervals['mean_iou_ci95'][1]:.4f}]. "
              f"Bootstrap: 1 000 парных повторов по {len(groups)} связанным группам тестовых фото. "
              'Интервал учитывает состав теста при фиксированных моделях.', '']
    pilot = Path('data/barcode_yolo/runs/pilot_10ep_320')
    if all((pilot/key/'test_metrics.json').exists() for key in ('base', 'synthetic')):
        target = OUT / 'yolo_pilot'
        target.mkdir(exist_ok=True)
        for name in ('results.json', 'experiment_config.json'):
            shutil.copyfile(pilot/name, target/name)
        lines += ['', '## YOLO11n: выполненный пилот', '',
                  'Две модели дообучены на CPU за 10 эпох, размер входа 320, batch 8, '
                  'AdamW lr=0,001, seed 42. Каждая стартовала с одинаковых COCO-весов. '
                  'Validation — 238 реальных фото, test — отдельные 2 000. '
                  'Mosaic, mixup и erasing выключены; остальные настройки аугментации общие. '
                  'Лучший checkpoint выбран по validation. Эти данные не являются полным шестисоставным '
                  'GPU-экспериментом и не заменяют его.', '',
                  '| Состав YOLO | Train | AP50 на test | mAP50–95 | Precision | Recall |',
                  '|---|---:|---:|---:|---:|---:|']
        for key in ('base', 'synthetic'):
            metrics = load(pilot/key/'test_metrics.json')
            t = metrics['test']
            dest = target / key
            dest.mkdir(exist_ok=True)
            shutil.copyfile(pilot/key/'test_metrics.json', dest/'test_metrics.json')
            shutil.copyfile(pilot/key/'results.png', dest/'learning_curves.png')
            with (pilot/key/'results.csv').open(newline='', encoding='utf-8') as stream:
                epochs = list(csv.reader(stream))
            with (dest/'epochs.tsv').open('w', newline='', encoding='utf-8') as stream:
                csv.writer(stream, delimiter='\t').writerows(epochs)
            lines.append(f"| {NAMES[key]} | {metrics['n_train']} | {t['metrics/mAP50(B)']:.4f} | "
                         f"{t['metrics/mAP50-95(B)']:.4f} | {t['metrics/precision(B)']:.4f} | {t['metrics/recall(B)']:.4f} |")
        lines += ['', 'В этом коротком запуске добавка 166 синтетических фото дала '
                  'ΔAP50 = +0,0077 и ΔmAP50–95 = +0,0257. '
                  'Это наблюдение одного seed и одного validation split; статистическая устойчивость '
                  'для YOLO пока не проверена. Полезность синтетики зависит от модели: '
                  'снижение у OpenCV + HGB + Ridge не означает обязательного снижения у YOLO.', '',
                  'Метрики и кривые: [папка пилота](../reports/barcodes/yolo_pilot). '
                  'Веса: `data/barcode_yolo/runs/pilot_10ep_320/{base,synthetic}/weights/best.pt`.', '']
    from barcode_yolo_report import full_yolo_section
    lines += full_yolo_section()
    quality_path = Path('reports/experiments/fid.json')
    if quality_path.is_file():
        quality = load(quality_path)
        lines += ['', '## Визуальная проверка синтетики', '',
                  f"FID между двумя непересекающимися реальными выборками равен {quality['reference_vs_real_control']:.2f}. "
                  f"Между реальной и синтетической выборками — {quality['reference_vs_synthetic']:.2f}. "
                  f"Для каждой группы взято по {quality['samples_per_group']} кадров с seed {quality['seed']}. "
                  'Расстояние рассчитано на признаках InceptionV3 pool3 при одинаковой предобработке. '
                  'На таком объёме FID используется как внутренняя сравнительная диагностика. '
                  'Разница показывает сдвиг визуального распределения. Влияние на локализацию проверено по метрикам детекторов.', '',
                  '[Выборки, настройки и FID](../reports/experiments/fid.json), '
                  '[UMAP трёх источников](../reports/experiments/figures/image_umap.png). '
                  'Воспроизведение: `python src/corpus_quality.py image` из корня проекта.', '']
    lines += ['',
              '## Ограничения и следующие эксперименты', '',
              'Все тестовые кадры содержат один размеченный штрихкод, и прежний метод всегда выдаёт одну рамку. '
              'Эта проверка не доказывает работу на пустых кадрах и нескольких штрихкодах. '
              'Искажения: на 160×160 применены Gaussian blur 7×7 (σ=1,35), яркость ×0,82 и шум N(0,9). '
              'Качество геометрической разметки синтетики не равнозначно полезности для реальных фотографий. '
              'Время обучения прежнего метода '
              'измерялось одновременно с подготовкой изображений YOLO и не является строгим сравнением скорости.', '',
              'YOLO11n — отдельный детектор с предобучением COCO и новым классом barcode. '
              'Скрипт `src/barcode_yolo.py` готовит фиксированную групповую validation-часть и шесть составов. '
              'В YOLO базовый пул дополнительно разделяется на train/validation; поэтому полные train меньше '
              '1 190. Сравнение добавок выполняется внутри одной модели при одинаковых настройках. '
              'Каждый вариант стартует с одинаковых исходных весов. Локальный короткий прогон и полный '
              'GPU-прогон являются разными экспериментами; завершённость проверяется по `test_metrics.json`.', '',
              'Числа: [JSON](../reports/barcodes/image_results.json), '
              '[bootstrap](../reports/barcodes/paired_bootstrap.json). '
              'Веса: `data/models/barcode_*.joblib`. '
              'Графики: [тест](../reports/barcodes/test_comparison.png), '
              '[кривые](../reports/barcodes/boosting_curves.png).', '',
              '## Сверка с заданием', '',
              'Для детекции выполнены четыре состава, контроль добавки одинакового объёма, групповые фолды, '
              'оценка разброса, парный интервал для полных вариантов, кривые, '
              'контролируемое искажение и измерение пика памяти процесса. '
              'Пять фолдов и шумовой тест относятся к OpenCV + HGB + Ridge. '
              'У дополнительного эксперимента YOLO зафиксированы одно разбиение, один seed, кривые и время. '
              'Отдельный замер VRAM и шумовой тест для YOLO отсутствуют. Исходная презентация иллюстрирует детекцию '
              'YOLO26n, в эксперименте использован YOLO11n. Согласование выбранных моделей с преподавателем '
              'в материалах не зафиксировано.', '']
    Path('docs/barcode_training.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(intervals, ensure_ascii=False))
    for key in keys:
        print(key, result['test'][key]['clean'])


if __name__ == '__main__':
    main()
