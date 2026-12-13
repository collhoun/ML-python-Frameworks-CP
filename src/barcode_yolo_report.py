"""Validate and summarize the completed six-variant Colab experiment."""

import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


RUN = Path('data/barcode_yolo/runs/full_50ep_640')
OUT = Path('reports/barcodes/yolo_full')
NAMES = {'base': 'База', 'manual': '+ ручные', 'synthetic': '+ синтетика',
         'joint': '+ обе добавки', 'full_base': 'Вся база',
         'full_synthetic': 'Вся база + синтетика'}
COUNTS = dict(zip(NAMES, [150, 316, 316, 482, 952, 4152]))
SOURCE = 'https://drive.google.com/drive/folders/1rZAUjTRKa51H_tnyLOXdEAdhja4iTKjN'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def full_yolo_section():
    if not (RUN / 'results.json').exists():
        return []
    summary, config = load(RUN / 'results.json'), load(RUN / 'experiment_config.json')
    records = {row['variant']: row for row in summary['results']}
    assert summary['all_six_complete'] and set(records) == set(NAMES)
    assert (config['epochs'], config['imgsz'], config['batch'], config['seed']) == (50, 640, 16, 42)
    assert config['dataset_sha256'] == sha256(Path('data/barcode_yolo/manifest.json'))
    assert config['weights_sha256'] == sha256(Path('data/models/yolo11n.pt'))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for key in NAMES:
        record = records[key]
        assert record['complete'] and record['config'] == config
        assert (record['n_train'], record['n_validation'], record['n_test']) == (COUNTS[key], 238, 2000)
        assert load(RUN/key/'test_metrics.json') == record
        with (RUN/key/'results.csv').open(encoding='utf-8', newline='') as stream:
            epochs = list(csv.DictReader(stream))
        assert [int(r['epoch']) for r in epochs] == list(range(1, 51))
        curves[key] = epochs
        weights = RUN/key/'weights/best.pt'
        assert weights.is_file() and sha256(weights) == record['best_weights_sha256']
        dest = OUT/key
        dest.mkdir(exist_ok=True)
        shutil.copyfile(RUN/key/'test_metrics.json', dest/'test_metrics.json')
        shutil.copyfile(RUN/key/'learning_curves.png', dest/'learning_curves.png')
        with (dest/'epochs.tsv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(epochs[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(epochs)
        t = record['test']
        for value in t.values():
            assert np.isfinite(value) and 0 <= value <= 1
        rows.append({'variant': key, 'n_train': record['n_train'],
                     'ap50': t['metrics/mAP50(B)'], 'map50_95': t['metrics/mAP50-95(B)'],
                     'precision': t['metrics/precision(B)'], 'recall': t['metrics/recall(B)'],
                     'training_minutes': float(epochs[-1]['time'])/60,
                     'wall_minutes_with_test': record['elapsed_this_invocation_seconds']/60,
                     'weights_verified': True})
    for name in ('results.json', 'experiment_config.json'):
        shutil.copyfile(RUN/name, OUT/name)
    with (OUT/'comparison.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    by_name = {r['variant']: r for r in rows}
    delta = {}
    for left, right in [('base', 'manual'), ('base', 'synthetic'), ('base', 'joint'), ('full_base', 'full_synthetic')]:
        a, b = by_name[left], by_name[right]
        delta[f'{right}_minus_{left}'] = {
            'ap50': b['ap50']-a['ap50'], 'map50_95': b['map50_95']-a['map50_95'],
            'training_time_ratio': b['training_minutes']/a['training_minutes']}
    analysis = {'completed_variants': 6, 'n_test': 2000, 'n_validation': 238,
                'source_folder': SOURCE, 'rows': rows, 'differences': delta,
                'protocol': 'one fixed grouped validation split, one seed, 50 epochs, best epoch selected on validation',
                'uncertainty': 'No confidence intervals or multiple-seed significance test for this YOLO run.'}
    (OUT/'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    labels = [NAMES[r['variant']]+'\nN='+str(r['n_train']) for r in rows]
    colors = ['#4169a1','#467d58','#db9547','#8064a2','#4169a1','#db9547']
    for ax, measure, title in zip(axes, ['ap50', 'map50_95'], ['AP50: реальный тест', 'mAP50–95: реальный тест']):
        values = [r[measure] for r in rows]
        ax.bar(np.arange(6), values, color=colors)
        ax.set_xticks(np.arange(6), labels, rotation=35, ha='right', fontsize=9)
        ax.set_ylim(0, 1.06)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
        for i, value in enumerate(values):
            ax.text(i, value+.015, f'{value:.4f}', ha='center', fontsize=9)
    fig.savefig(OUT/'test_comparison.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for key, epochs in curves.items():
        ax.plot([int(r['epoch']) for r in epochs], [float(r['metrics/mAP50-95(B)']) for r in epochs],
                label=NAMES[key], linestyle='--' if key.startswith('full_') else '-')
    ax.set(xlabel='Эпоха', ylabel='mAP50–95 на validation', title='YOLO11n: 50 эпох, размер 640')
    ax.legend(ncol=2)
    ax.grid(alpha=.2)
    fig.savefig(OUT/'validation_curves.png', dpi=160)
    plt.close(fig)
    lines = ['', '## YOLO11n: завершённый эксперимент в Colab', '',
             'Обучены все шесть вариантов по 50 эпох, вход 640, batch 16, seed 42. '
             f"Ultralytics {config['ultralytics']}, PyTorch {config['torch']}, CUDA, AdamW lr=0,001. "
             'Начальные COCO-веса, аугментации, validation и test общие. '
             'Проверены одинаковые конфигурации, исходные веса и SHA-256 подготовленного набора. '
             'В каждом CSV ровно 50 эпох; SHA-256 всех шести скачанных best.pt совпали с test_metrics.json. '
             'Лучшая эпоха каждого варианта выбрана по validation. Test — 2 000 реальных фото, '
             'validation — отдельные 238. Полный исходный train здесь равен 952, поскольку 238 '
             'из очищенного пула 1 190 выделены для validation.', '',
             '| Состав YOLO | Train | AP50 | mAP50–95 | Precision | Recall | Обучение, мин |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {NAMES[r['variant']]} | {r['n_train']} | {r['ap50']:.4f} | {r['map50_95']:.4f} | "
                     f"{r['precision']:.4f} | {r['recall']:.4f} | {r['training_minutes']:.1f} |")
    a = delta['synthetic_minus_base']
    b = delta['full_synthetic_minus_full_base']
    lines += ['', '### Выводы по YOLO', '',
              f"На малой базе добавка 166 синтетических фото повысила AP50 на {a['ap50']*100:.2f} п.п., "
              f"mAP50–95 — на {a['map50_95']*100:.2f} п.п. Это наблюдение одного запуска.", '',
              'Ручная добавка и обе добавки вместе повысили AP50 относительно малой базы, '
              'но снизили mAP50–95. Поэтому совместный вариант с AP50 0,9991 нельзя назвать '
              'лучшим по точности координат: его mAP50–95 равен 0,6680 против 0,7150 у базы. '
              'Причина ухудшения строгой метрики без отдельного анализа ошибок не установлена.', '',
              f"На всей базе добавка 3 200 синтетических дала ΔmAP50–95 = {b['map50_95']:+.6f} "
              f"({b['map50_95']*100:+.2f} п.п.) при ΔAP50 = {b['ap50']:+.6f}. "
              f"Обучение заняло в {b['training_time_ratio']:.2f} раза больше времени. "
              'В этом запуске заметного выигрыша от большого объёма синтетики нет.', '',
              'Это один seed и одно групповое validation-разбиение; пять фолдов выше относятся '
              'к прежнему методу OpenCV + HGB + Ridge. Статистическая значимость изменений YOLO '
              'не проверялась. Малые ручная и синтетическая добавки имеют одинаковый объём 166; '
              'число шагов оптимизатора при одинаковом числе эпох меняется с размером train. '
              'Для полной базы варианты с ручной добавкой и с обеими добавками не запускались.', '',
              'Источник: [результаты Colab]('+SOURCE+'). '
              'Локальные [метрики](../reports/barcodes/yolo_full/results.json), '
              '[таблица](../reports/barcodes/yolo_full/comparison.tsv), '
              '[сравнение](../reports/barcodes/yolo_full/test_comparison.png), '
              '[кривые validation](../reports/barcodes/yolo_full/validation_curves.png). '
              'Веса сохранены на Диске и в `data/barcode_yolo/runs/full_50ep_640/<вариант>/weights/best.pt`.', '']
    (OUT/'summary.md').write_text('\n'.join(lines).lstrip(), encoding='utf-8')
    print(json.dumps(analysis['differences'], ensure_ascii=False))
    return lines


if __name__ == '__main__':
    print('\n'.join(full_yolo_section()))
