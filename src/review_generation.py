"""Генерация отзывов по трём марковским моделям, по одной на каждый класс тональности"""

import random
import re
from collections import Counter, defaultdict

from .rureviews_data import CLASSES, normalize


def trigrams(reviews):
    # Сохраняем повторы в списке продолжений
    # Так вероятность выбора слова соответствует его частоте в обучающих текстах
    transitions = defaultdict(list)
    for text in reviews:
        words = normalize(text).split()
        if len(words) < 3 or any(re.search(r"[0-9]{5}|https|www", w) for w in words):
            continue
        tokens = ["", ""] + words + [""]
        for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
            transitions[a, b].append(c)
    return transitions


def draw(model, rng):
    a = b = ""
    words = []
    branches = 0
    for _ in range(33):
        choices = model[a, b]
        word = rng.choice(choices)
        if word == "":
            break
        if len(words) >= 2 and any(x != word for x in choices):
            branches += 1
        words.append(word)
        a, b = b, word
    if not 6 <= len(words) <= 32 or not branches:
        return None
    if len(set(words)) < 0.65 * len(words) or any(
        a == b for a, b in zip(words, words[1:])
    ):
        return None
    return " ".join(words)


def generate(source, counts, forbidden, seed):
    """Начинаем генерацию без начальных слов из готового отзыва"""
    rng = random.Random(seed)
    accepted, rejected = [], Counter()
    seen = set(forbidden)
    for label in CLASSES:
        subset = source.loc[source.sentiment.eq(label), "review"]
        model = trigrams(subset)
        if not model["", ""]:
            raise ValueError("No training sentences in " + label)
        needed = int(counts[label])
        for _ in range(200 * needed):
            words = draw(model, rng)
            if not words:
                rejected["length_repetition_or_no_branch"] += 1
                continue
            if words in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(words)
            accepted.append(
                dict(
                    review=words[0].upper() + words[1:] + ".",
                    sentiment=label,
                    method="trigram",
                    synthetic_id=f"gen-{seed}-{len(accepted):06d}",
                )
            )
            needed -= 1
            if not needed:
                break
        if needed:
            raise RuntimeError(
                f"Not enough unique samples for {label}: {needed} missing"
            )
    return accepted, dict(rejected)
