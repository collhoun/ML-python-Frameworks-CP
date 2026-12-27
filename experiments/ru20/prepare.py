"""Отбор 20 000 отзывов с сохранением связи преобразованных текстов с исходными"""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import csv
import json
import random
import re
import zipfile
from .generate import ROOT, SOURCE, LABELS, normalize

# Заменяем только целые слова с сохранением части речи
LEXICON = {
    "быстро": "оперативно",
    "быстрая": "оперативная",
    "отлично": "прекрасно",
    "отличная": "замечательная",
    "отличный": "замечательный",
    "отличные": "замечательные",
    "отличное": "замечательное",
    "замечательный": "отличный",
    "замечательная": "отличная",
    "прекрасно": "отлично",
    "ужасно": "кошмарно",
    "ужасное": "отвратительное",
    "ужасный": "отвратительный",
    "ужасная": "отвратительная",
    "плохое": "скверное",
    "советую": "рекомендую",
    "рекомендую": "советую",
    "реально": "действительно",
    "совершенно": "абсолютно",
    "действительно": "реально",
    "абсолютно": "совершенно",
    "снова": "опять",
    "опять": "снова",
    "немного": "чуть-чуть",
    "слегка": "немного",
    "немножко": "немного",
    "примерно": "приблизительно",
    "приблизительно": "примерно",
    "заказала": "купила",
    "купила": "заказала",
    "брала": "покупала",
    "покупала": "брала",
    "покупкой": "приобретением",
    "брюки": "штаны",
    "штаны": "брюки",
    "картинке": "фотографии",
    "фотке": "фотографии",
    "снимке": "фото",
    "нитки": "ниточки",
    "ниток": "ниточек",
    "платье": "платьице",
    "платьице": "платье",
    "кофта": "кофточка",
    "кофточка": "кофта",
    "куртка": "курточка",
    "футболка": "футболочка",
    "блузка": "блуза",
    "блуза": "блузка",
    "юбка": "юбочка",
    "свитер": "свитерок",
    "сумка": "сумочка",
    "сумочка": "сумка",
    "шапка": "шапочка",
    "шарф": "шарфик",
    "рубашка": "рубашечка",
    "ткань": "материя",
    "дырка": "дыра",
    "дыра": "дырка",
    "скоро": "вскоре",
    "практически": "почти",
    "почти": "практически",
}


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def supported(t):
    w = normalize(t).split()
    return 5 <= len(w) <= 52 and not re.search(
        r"https?://|[0-9]{6,}|@|www\.|[\u4e00-\u9fff]|[a-zA-Z]{6,}", t
    )


def translate_score(src, dst):
    if not supported(src) or not supported(dst):
        return -1
    a, b = normalize(src).split(), normalize(dst).split()
    if a == b or re.findall(r"\d+", src) != re.findall(r"\d+", dst):
        return -1
    if abs(len(a) - len(b)) > max(3, len(a) * 0.3):
        return -1
    if re.search(
        r"\b(пари|тариф|темпы|роста экономики|защита прав|корабль|лаборатория|бракосочетание|изображение продукта|отправитель|брак с|ветка|картина|деревня)\b",
        dst.lower(),
    ):
        return -1
    if any(a.count(t) != b.count(t) for t in ("не", "нет", "без", "но", "никогда")):
        return -1
    if any(w == u for w, u in zip(b, b[1:])):
        return -1
    return (
        0.55 * SequenceMatcher(None, a, b, autojunk=False).ratio()
        + 0.45 * SequenceMatcher(None, " ".join(a), " ".join(b), autojunk=False).ratio()
    )


def synonym(row, rng, keys):
    t = row["review"]
    if not supported(t):
        return
    matches = [
        m for m in re.finditer(r"\b[а-яё]+\b", t, re.I) if m[0].lower() in LEXICON
    ]
    rng.shuffle(matches)
    for m in matches:
        start, end = m.span()
        w = m[0].lower()
        alt = LEXICON[w]
        if m[0].isupper():
            alt = alt.upper()
        elif m[0][0].isupper():
            alt = alt.capitalize()
        dst = t[:start] + alt + t[end:]
        if normalize(dst) in keys or alt.lower() in row["normalized"].split():
            continue
        return dst


def prepare():
    rng = random.Random(231)
    with (SOURCE / "split.csv").open() as s:
        real = {r["source_id"]: r for r in csv.DictReader(s)}
    keys = {r["normalized"] for r in real.values()}
    keys.update(
        normalize(json.loads(x)["review"])
        for x in (SOURCE / "ozon_annotated.jsonl").read_text().splitlines()
    )
    extras = json.loads(
        (
            SOURCE.parents[1] / "annotation/reviews/independent/extra_blind_A.json"
        ).read_text()
    )
    keys.update(normalize(r["data"]["review_text"]) for r in extras)
    pools = defaultdict(list)
    for r in real.values():
        pools[int(r["fold"]), r["sentiment"]].append(r)
    with zipfile.ZipFile(SOURCE / "rureviews_mix.zip") as z:
        back = [
            r
            for r in map(json.loads, z.open("synthetic_reviews.jsonl"))
            if r["method"] == "back_translation"
        ]
    translations = defaultdict(list)
    for row in back:
        src = real[row["source_id"]]
        assert src["sentiment"] == row["sentiment"] and int(src["fold"]) != -1
        q = translate_score(src["review"], row["review"])
        if q > 0:
            translations[int(src["fold"]), src["sentiment"]].append(
                (q, rng.random(), row)
            )
    chosen = set()
    generated = []
    ids = []

    def add(method, source, output, fold):
        norm = normalize(output)
        assert norm not in keys and source["source_id"] not in chosen
        chosen.add(source["source_id"])
        keys.add(norm)
        ids.append(source["source_id"])
        generated.append(
            dict(
                synthetic_id=method + ":" + source["source_id"],
                method=method,
                source_id=source["source_id"],
                fold=fold,
                sentiment=source["sentiment"],
                review=output,
            )
        )

    for fold in range(5):
        for j, label in enumerate(LABELS):
            group = pools[fold, label]
            rng.shuffle(group)
            quota = 133 + int(fold % 3 == j)
            candidates = sorted(translations[fold, label], reverse=True)
            scores = []
            for score, _, row in candidates:
                if normalize(row["review"]) in keys:
                    continue
                add("back_translation", real[row["source_id"]], row["review"], fold)
                scores.append(score)
                if len(scores) == quota:
                    break
            assert len(scores) == quota
            n = 0
            for src in group:
                if src["source_id"] in chosen:
                    continue
                text = synonym(src, rng, keys)
                if text:
                    add("synonym", src, text, fold)
                    n += 1
                    if n == 200:
                        break
            assert n == 200
            ids.extend(
                [r["source_id"] for r in group if r["source_id"] not in chosen][
                    : 1066 + int(fold % 3 != j) - quota - n
                ]
            )
            print(
                fold,
                label,
                "translations",
                len(candidates),
                round(min(scores), 3),
                round(sum(scores) / len(scores), 3),
            )
    for j, label in enumerate(LABELS):
        # Подвыборку теста фиксируем заранее, фильтр исходных отзывов к ней не применяем
        ids.extend(
            r["source_id"] for r in rng.sample(pools[-1, label], 1333 + int(j == 2))
        )
    assert len(set(ids)) == len(ids) == 20000 and len(generated) == 5000
    assert Counter(int(real[i]["fold"]) for i in ids) == {
        -1: 4000,
        **dict.fromkeys(range(5), 3200),
    }
    assert Counter(r["method"] for r in generated) == {
        "synonym": 3000,
        "back_translation": 2000,
    }
    for row in back:
        if (
            row["source_id"] in chosen
            and row["synthetic_id"] != row["method"] + ":" + row["source_id"] + ":0"
        ):
            raise ValueError("Unknown parent")
    write_jsonl(ROOT / "transformations.jsonl", generated)
    (ROOT / "real_ids.json").write_text(json.dumps(ids))
    print(Counter((r["method"], r["sentiment"]) for r in generated))


if __name__ == "__main__":
    prepare()
