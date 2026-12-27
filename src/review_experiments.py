"""Оценка тональности на пяти разбиениях и отдельном тесте RuReviews"""

import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import resource
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from review_synthesis import LABELS, normalized


DATA = Path('data')
OUT = Path('reports/experiments')
SEED = 42
EPOCHS = 6
SMALL = 300
CASES = ('base', 'manual', 'synthetic', 'joint')
RUSSIAN = {'отрицательный': 'negative', 'нейтральный': 'neutral', 'положительный': 'positive'}


def read_tsv(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file, delimiter='\t'))


def prepare():
    original = read_tsv(DATA / 'women-clothing-accessories.3-class.balanced.csv')
    groups = defaultdict(list)
    excluded = Counter()
    for i, row in enumerate(original):
        value = row['review']
        key = normalized(value)
        if not key or re.search('[\u0080-\u009f]', value):
            excluded['blank_or_encoding'] += 1
            continue
        label = 'neutral' if row['sentiment'] == 'neautral' else row['sentiment']
        groups[key].append((f'rureviews-{i + 1}', value, label))
    clean = []
    for group in groups.values():
        if len({r[2] for r in group}) > 1:
            excluded['conflicting_label'] += len(group)
        else:
            clean.append(group[0])
            excluded['duplicate'] += len(group) - 1
    syn_rows = read_tsv(DATA / 'synthetic/rureviews/full_90000/reviews.tsv')
    synthetic = [(r['review_id'], r['review'], r['sentiment']) for r in syn_rows]
    snapshot = json.loads((DATA / 'annotation/reviews/ozon_snapshot.json').read_text())
    seen = set(groups)
    manual = []
    for row in snapshot:
        mark1 = row['annotator_1'].strip().casefold()
        mark2 = row['annotator_2'].strip().casefold()
        final = (row['final_label'] or '').strip().casefold()
        mark = final or (mark1 if mark1 == mark2 else '')
        key = normalized(row['review_text'])
        if mark not in RUSSIAN or not key or key in seen:
            excluded['manual_unresolved_or_duplicate'] += 1
            continue
        seen.add(key)
        manual.append((f"ozon-{row['review_id']}", row['review_text'], RUSSIAN[mark]))
    synthetic_keys = {normalized(r[1]) for r in synthetic}
    if len(synthetic_keys) != len(synthetic) or synthetic_keys.intersection(seen):
        raise ValueError('Text overlap between synthetic and real data')
    return clean, manual, synthetic, dict(excluded)


def corrupt(text, rng):
    def swap(match):
        word = match.group()
        if rng.random() >= 0.15:
            return word
        i = rng.randrange(1, len(word) - 1)
        return word[:i - 1] + word[i] + word[i - 1] + word[i + 1:]
    return re.sub(r'[А-ЯЁа-яё]{4,}', swap, text)


def score(true, pred):
    return float(f1_score(true, pred, labels=np.arange(3), average='macro', zero_division=0))


def sample_balanced(indices, labels, counts, rng):
    return np.concatenate([rng.choice(indices[labels[indices] == i], size=counts[i], replace=False) for i in range(3)])


def fit(x, y, train, val, noisy):
    model = SGDClassifier(loss='log_loss', alpha=1e-5, learning_rate='constant', eta0=0.1,
                          average=True, random_state=SEED)
    order = np.random.default_rng(SEED)
    curve = []
    started = perf_counter()
    training_time = 0.0
    for epoch in range(EPOCHS):
        shuffled = order.permutation(train)
        tick = perf_counter()
        model.partial_fit(x[shuffled], y[shuffled], classes=np.arange(3))
        training_time += perf_counter() - tick
        probs = model.predict_proba(x[val])
        curve.append({'epoch': epoch + 1, 'validation_f1': score(y[val], probs.argmax(axis=1)),
                      'validation_loss': float(log_loss(y[val], probs, labels=np.arange(3)))})
    pred = model.predict(x[val])
    damaged = model.predict(noisy)
    result = {'n_train': len(train), 'f1': score(y[val], pred), 'f1_noisy': score(y[val], damaged),
              'f1_by_class': f1_score(y[val], pred, labels=np.arange(3), average=None, zero_division=0).tolist(),
              'confusion': confusion_matrix(y[val], pred, labels=np.arange(3)).tolist(),
              'fit_seconds': training_time, 'run_seconds': perf_counter() - started, 'epochs': curve}
    return model, result, pred, damaged


def char_perplexity(train, datasets):
    counts = defaultdict(Counter)
    vocab = set()
    for text in train:
        previous = '^'
        for char in text.casefold() + '$':
            vocab.add(char)
            counts[previous][char] += 1
            previous = char
    totals = {c: sum(row.values()) for c, row in counts.items()}
    answers = {}
    for name, texts in datasets.items():
        loss, n = 0.0, 0
        for text in texts:
            previous = '^'
            for char in text.casefold() + '$':
                loss -= math.log((counts[previous][char] + 0.1) / (totals.get(previous, 0) + 0.1 * (len(vocab) + 1)))
                previous = char
                n += 1
        answers[name] = math.exp(loss / n)
    return answers


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA / 'models').mkdir(exist_ok=True)
    real, manual, synth, excluded = prepare()
    rows = real + manual + synth
    names, texts, marks = map(list, zip(*rows))
    labels = np.array([LABELS.index(label) for label in marks])
    real_indices = np.arange(len(real))
    h = np.arange(len(real), len(real) + len(manual))
    s = np.arange(len(real) + len(manual), len(rows))
    h_dist = [int(np.sum(labels[h] == label)) for label in range(3)]
    pool, test = train_test_split(real_indices, test_size=0.2, random_state=SEED, stratify=labels[real_indices])
    print(f'Text: {len(pool)} train pool, {len(test)} test, {len(h)} manual, {len(s)} synthetic', flush=True)
    started = perf_counter()
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(3, 4), n_features=2**17, dtype=np.float32)
    x = vectorizer.transform(texts)
    rng_noise = random.Random(SEED + 1)
    noisy = vectorizer.transform([corrupt(text, rng_noise) for text in texts[:len(real)]])
    print(f'Text features built in {perf_counter() - started:.1f}s', flush=True)
    results = {'format': 1, 'seed': SEED, 'labels': LABELS, 'excluded': excluded, 'manual_counts': h_dist,
               'training_pool': len(pool), 'test_size': len(test), 'cv': {}, 'test': {}}
    splits = {'real_test': [names[i] for i in test], 'real_pool': [names[i] for i in pool], 'cv': [], 'test_small': {}}
    for ni, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(pool, labels[pool]), start=1):
        rng = np.random.default_rng(SEED + ni)
        small = sample_balanced(pool[tr], labels, [SMALL // 3] * 3, rng)
        addon = sample_balanced(s, labels, h_dist, rng)
        val = pool[va]
        sets = {'base': small, 'manual': np.r_[small, h], 'synthetic': np.r_[small, addon], 'joint': np.r_[small, h, addon]}
        splits['cv'].append({'fold': ni, 'base': [names[i] for i in small], 'validation': [names[i] for i in val],
                             'synthetic': [names[i] for i in addon]})
        for case, indices in sets.items():
            _, result, _, _ = fit(x, labels, indices, val, noisy[val])
            results['cv'].setdefault(case, []).append(result)
        print(f'Text finished fold {ni}/5', flush=True)
    rng = np.random.default_rng(SEED)
    small = sample_balanced(pool, labels, [SMALL // 3] * 3, rng)
    addon = sample_balanced(s, labels, h_dist, rng)
    sets = {'base': small, 'manual': np.r_[small, h], 'synthetic': np.r_[small, addon], 'joint': np.r_[small, h, addon],
            'full_base': pool, 'full_synthetic': np.r_[pool, s]}
    splits['test_small'] = {'base': [names[i] for i in small], 'synthetic': [names[i] for i in addon]}
    predictions = {}
    for case, indices in sets.items():
        model, result, pred, damaged = fit(x, labels, indices, test, noisy[test])
        results['test'][case] = result
        predictions[case] = {'clean': pred.tolist(), 'noisy': damaged.tolist()}
        joblib.dump({'vectorizer': vectorizer, 'model': model, 'labels': LABELS}, DATA / 'models' / f'text_{case}.joblib', compress=3)
        print(f"Text test {case}: {result['f1']:.4f}", flush=True)
    results['char_bigram_perplexity'] = char_perplexity((texts[i] for i in pool),
        {'real_test': (texts[i] for i in test), 'manual': (texts[i] for i in h), 'synthetic': (texts[i] for i in s)})
    results['peak_rss_bytes_macos'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (OUT / 'text_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (DATA / 'text_splits.json').write_text(json.dumps(splits, ensure_ascii=False))
    (DATA / 'text_predictions.json').write_text(json.dumps({'ids': splits['real_test'], 'true': labels[test].tolist(), 'pred': predictions}))


if __name__ == '__main__':
    main()
