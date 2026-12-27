"""Сводка пилотных опытов, доверительные интервалы и графики"""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from barcode_experiments import ap, assemble
from review_experiments import score


OUT = Path('reports/experiments')
DATA = Path('data')
FIG = OUT / 'figures'
NAMES = ('Исходный', 'Ручное', 'Синтетика', 'Совместное', 'Полный', 'Полный + синт.')
CASES = ('base','manual','synthetic','joint','full_base','full_synthetic')
SHORT = dict(zip(CASES, NAMES))
PALETTE = ('#44658d', '#ac7239', '#448366', '#794b7c', '#285880', '#258483')


def finish(fig, name):
    fig.savefig(FIG / (name + '.png'), dpi=170)
    plt.close(fig)


def paired(text, image, groups, rounds=220):
    rng = np.random.default_rng(42)
    y = np.array(text['true'])
    a = np.array(text['pred']['full_base']['clean'])
    b = np.array(text['pred']['full_synthetic']['clean'])
    ix = np.arange(len(y))
    text_diff = []
    for _ in range(rounds):
        s = rng.choice(ix, len(ix), replace=True)
        text_diff.append(score(y[s], b[s]) - score(y[s], a[s]))
    groups_ix = defaultdict(list)
    for i, name in enumerate(image['ids']):
        groups_ix[groups[name]].append(i)
    clusters = list(groups_ix.values())
    effects = []
    old, new = ({k: np.array(v[k]) for k in ['iou','confidence']} for v in (image['pred']['full_base'], image['pred']['full_synthetic']))
    for _ in range(rounds):
        s = np.concatenate([clusters[g] for g in rng.integers(len(clusters), size=len(clusters))])
        effects.append(ap(new['iou'][s], new['confidence'][s], .5) - ap(old['iou'][s], old['confidence'][s], .5))
    return {'paired_bootstrap_rounds': rounds, 'text_full_synthetic_minus_base_ci95': np.quantile(text_diff, [.025,.975]).tolist(),
            'image_full_synthetic_minus_base_ci95': np.quantile(effects, [.025,.975]).tolist(), 'image_test_groups':len(clusters)}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    text = json.loads((OUT / 'text_results.json').read_text())
    image = json.loads((OUT / 'image_results.json').read_text())
    t_preds = json.loads((DATA / 'text_predictions.json').read_text())
    i_preds = json.loads((DATA / 'image_predictions.json').read_text())
    rows, _, _ = assemble()
    bounds = paired(t_preds, i_preds, {r['id']:r['group'] for r in rows})
    cv = {}
    for modality, values in (('text', text), ('image', image)):
        cv[modality] = {}
        for name, folds in values['cv'].items():
            a = [r['f1'] if modality=='text' else r['clean']['ap50'] for r in folds]
            mean = float(np.mean(a))
            sd = float(np.std(a, ddof=1))
            radius = float(student_t.ppf(.975, len(a)-1) * sd / np.sqrt(len(a)))
            cv[modality][name] = {'mean': mean, 'sd': sd, 'values': a,
                                  'descriptive_t_interval95': [mean-radius, mean+radius]}
    overlaps = [a['iou'] for a in image['agreement'] if a['iou'] is not None]
    agreement = {'pairs': len(image['agreement']), 'comparable':len(overlaps), 'mean':float(np.mean(overlaps)),
                 'median':float(np.median(overlaps)), 'iou75':sum(v >= .75 for v in overlaps),
                 'iou50':sum(v >= .50 for v in overlaps), 'frame_count_mismatch':sum(a['boxes1']!=a['boxes2'] for a in image['agreement'])}
    time = {f'annotator_{i}_minutes':sum(a[f'time{i}'] or 0 for a in image['agreement'])/60 for i in (1,2)}
    (OUT / 'summary.json').write_text(json.dumps({'cv':cv,'agreement':agreement,'image_label_time':time,**bounds},ensure_ascii=False,indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.45), layout='constrained')
    ax.hist(overlaps, bins=np.linspace(.5, 1, 16), color=PALETTE[0], edgecolor='white')
    ax.axvline(agreement['median'], color=PALETTE[1], label=f"Медиана {agreement['median']:.3f}")
    ax.set_xlabel('IoU рамок двух участников')
    ax.set_ylabel('Фотографии')
    ax.legend(frameon=False)
    finish(fig, 'manual_boxes_iou')
    for mode, values in (('text', text),('image', image)):
        fig, ax = plt.subplots(figsize=(8.0, 4.0), layout='constrained')
        raw, noisy = zip(*[(values['test'][c]['f1'], values['test'][c]['f1_noisy']) if mode == 'text' else
                           (values['test'][c]['clean']['ap50'],values['test'][c]['noisy']['ap50']) for c in CASES])
        x = np.arange(len(CASES))
        ax.bar(x-.19, raw, .36, color=PALETTE[0], label='Чистый тест')
        ax.bar(x+.19, noisy, .36, color='#9eb7cb', label='Тот же тест с шумом')
        ax.set_xticks(x, NAMES, fontsize=8)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        ax.set_ylabel('Macro-F1' if mode=='text' else 'AP при IoU 0,50')
        finish(fig, f'{mode}_test')

        fig, ax = plt.subplots(figsize=(7.2, 3.6), layout='constrained')
        for i, (name, folds) in enumerate(values['cv'].items()):
            if mode=='text':
                x = [r['epoch'] for r in folds[0]['epochs']]
                y = np.mean([[r['validation_f1'] for r in f['epochs']] for f in folds], axis=0)
            else:
                x = [r['iteration'] for r in folds[0]['curve']]
                y = np.mean([[r['ap50'] for r in f['curve']] for f in folds], axis=0)
            ax.plot(x, y, '.-', color=PALETTE[i], label=SHORT[name])
        ax.set_xlabel('Эпоха' if mode=='text' else 'Итерация бустинга')
        ax.set_ylabel('Macro-F1, среднее по фолдам' if mode=='text' else 'AP50, среднее по фолдам')
        ax.legend(frameon=False,ncol=2)
        finish(fig, f'{mode}_curve')

    fig, ax = plt.subplots(figsize=(6.4,3.7),layout='constrained')
    matrix = np.array(text['test']['full_base']['confusion'])
    chart = ax.imshow(matrix, cmap='Blues')
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, str(matrix[i, j]), ha='center', va='center',
                color='white' if matrix[i, j] > matrix.max() / 2 else '#172336',
            )
    axes = ['Отрицательный','Нейтральный','Положительный']
    ax.set_xticks(range(3),axes,fontsize=8)
    ax.set_yticks(range(3),axes,fontsize=8)
    ax.set_xlabel('Предсказание')
    ax.set_ylabel('Исходная метка')
    fig.colorbar(chart,ax=ax)
    finish(fig,'text_confusion')
    print(json.dumps({'cv':cv,'agreement':agreement,**bounds},ensure_ascii=False))


if __name__ == '__main__':
    main()
