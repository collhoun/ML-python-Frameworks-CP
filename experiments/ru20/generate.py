"""Локальная генерация русскоязычных отзывов с сохранением каждой готовой партии"""

from .scenarios import situation
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import time

ROOT = Path("data/ru20_v2")
SOURCE = Path("data/final/text")
MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
SHA = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
LABELS = ("negative", "neutral", "positive")


GROUPS = [
    "платье в горошек|сарафан|вечернее платье|платье для офиса|платье на запах|платье-рубашка|платье миди|летний комбинезон|юбка плиссе|юбка-карандаш|длинная юбка",
    "джинсы|брюки с высокой посадкой|льняные брюки|легинсы|джинсовые шорты|брюки палаццо|капри|джоггеры|велосипедки|классические брюки|спортивные штаны",
    "блузка|хлопковая рубашка|футболка с принтом|майка|топ|лонгслив|футболка оверсайз|рубашка в клетку|туника|боди|белая футболка|тельняшка",
    "кардиган|водолазка|свитер|толстовка|джемпер|вязаная кофта|худи|свитшот|безрукавка|кофта на молнии|спортивный костюм",
    "куртка|пальто|ветровка|короткий пуховик|парка|плащ|тренч|джинсовка|жакет|пиджак|утеплённый жилет",
    "купальник|пижама|домашний костюм|халат|бюстгальтер|трусы|спортивный топ|носки|чулки|тёплые колготки|термобельё|ночная сорочка",
    "рюкзак|клатч|поясная сумка|сумка через плечо|кошелёк|косметичка|дорожная сумка|картхолдер|сумка для офиса",
    "серёжки|браслет|кольцо|кулон|цепочка|брошь|бусы|подвеска|заколка|крабик для волос|часы|солнцезащитные очки|ободок",
    "шапка|палантин|кепка|панама|шарф|варежки|перчатки|снуд|платок|ремень|повязка на голову|шляпа",
]
STYLES = [
    "Как в отзыве с телефона, 10–15 слов. Без длинных фраз.",
    "Разговорно, 12–18 слов, от первого лица.",
    "Одной фразой про одну деталь, 8–13 слов.",
    "Два простых предложения, 16–24 слова, упомяни обстоятельство покупки.",
    "Пиши неформально, как после примерки или распаковки, 9–16 слов.",
    "Поделись конкретным опытом, 14–22 слова, без рекламы.",
    "Без названия товара, сразу к делу, 7–13 слов.",
    "Сравни с описанием или фото, 10–18 слов, обычная речь.",
    "Начни с наблюдения после использования, 12–19 слов.",
    "Пара коротких фраз, естественные эмоции, до 15 слов.",
]
FEELINGS = {
    "negative": [
        "Покупка разочаровала. Укажи конкретный недостаток.",
        "Тебе не понравилась покупка, объясни почему.",
        "Тебе не подошло, расскажи, что расстроило.",
    ],
    "neutral": [
        "Сообщи только факты о товаре без похвалы, жалоб и выводов.",
        "Нейтрально опиши деталь, ни слова о том, хорошая вещь или плохая.",
        "Опиши, что пришло. Только наблюдения, размер или детали без оценочных слов.",
    ],
    "positive": [
        "Покупкой довольна. Укажи конкретное достоинство.",
        "Вещь понравилась, поделись причиной.",
        "Товар оправдал ожидания. Напиши, чем порадовал.",
    ],
}


def prompt_batch(label, index, n):
    seed = 20771 + index * 7 + LABELS.index(label)
    rng = random.Random(seed)
    style = STYLES[index % len(STYLES)]
    feeling = FEELINGS[label][index % 3]
    prefix = (
        "Пиши по-русски как обычная покупательница. Оставь один короткий отзыв о товаре в интернет-магазине. "
        + feeling
        + " "
        + style
        + " Придерживайся указанного факта. Без новых событий, метафор, перечислений и пояснений. Только отзыв.\n"
    )
    prompts = []
    for _ in range(n):
        i = rng.randrange(len(GROUPS))
        item = rng.choice(GROUPS[i].split("|"))
        prompts.append(prefix + item + ". " + situation(i, label, rng))
    return seed, prompts


def normalize(t):
    return re.sub(r"[^0-9а-яёa-z]+", " ", t.lower()).strip()


def banned():
    with (SOURCE / "split.csv").open() as s:
        keys = set(x["normalized"] for x in csv.DictReader(s))
    for filename in ("ozon_annotated.jsonl", "full.jsonl"):
        with (SOURCE / filename).open() as s:
            keys.update(normalize(json.loads(x)["review"]) for x in s)
    extras = Path("data/annotation/reviews/independent/extra_blind_A.json")
    if extras.exists():
        keys.update(
            normalize(row["data"]["review_text"])
            for row in json.loads(extras.read_text())
        )
    return keys


def problem(t):
    w = normalize(t).split()
    if not 5 <= len(w) <= 39:
        return "length"
    if re.search(r'[^\u0400-\u04FFa-zA-Z0-9 …,.:;()!?%+«»“”"„№°—–/₽$~\'-]', t) or len(
        re.findall("[а-яёА-ЯЁ]", t)
    ) < 0.55 * len(t):
        return "language"
    if re.search(
        r"https?|www|@|[0-9]{5}|[a-z]{4}|отзыв|оценк[уа]|зв[её]зд|маркетплейс|вот текст|нейтральн\w* тон|названи[ея] товара|без оценок|как ии|положительный|отрицательный",
        t.lower(),
    ):
        return "meta"
    if (
        len(set(w)) < 0.68 * len(w)
        or len(set(zip(w, w[1:]))) != len(w) - 1
        or any(a == b for a, b in zip(w, w[1:]))
    ):
        return "repeat"
    if w[-1] in {
        "а",
        "об",
        "на",
        "под",
        "как",
        "из",
        "и",
        "что",
        "или",
        "но",
        "с",
        "для",
        "без",
        "у",
        "по",
        "от",
        "в",
        "к",
        "во",
        "не",
    }:
        return "incomplete"
    return ""


class Screen:
    def __init__(self):
        self.seen = banned()
        self.posts = defaultdict(list)
        self.shingles = []

    def consider(self, t):
        why = problem(t)
        if why:
            return why
        key = normalize(t)
        if key in self.seen:
            return "duplicate"
        w = key.split()
        g = set(zip(w, w[1:]))
        hits = Counter(i for pair in g for i in self.posts[pair])
        if any(n / (len(g) + self.shingles[i] - n) >= 0.65 for i, n in hits.items()):
            return "similar"
        for pair in g:
            self.posts[pair].append(len(self.shingles))
        self.shingles.append(len(g))
        self.seen.add(key)
        return ""


def batches(folder):
    for f in sorted(folder.glob("batch_*.json")):
        yield json.loads(f.read_text())


def produce(args):
    import mlx.core as mx
    from mlx_lm import load
    from .decode import generate
    from mlx_lm.models.cache import make_prompt_cache

    model_path = ROOT / "model"
    with (model_path / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong model")
    model, tok = load(str(model_path))
    dest = ROOT / args.folder
    dest.mkdir(exist_ok=True, parents=True)
    screen = Screen()
    totals = Counter()
    indices = Counter()
    start = time.monotonic()
    for item in batches(dest):
        for row in item["rows"]:
            if not row["rejection"]:
                assert not screen.consider(row["review"])
                totals[item["label"]] += 1
        indices[item["label"]] += 1
    print("resumed", dict(totals), flush=True)
    mx.set_cache_limit(2 * 1024**3)
    targets = dict(zip(LABELS, args.per_class or [args.target] * 3))
    while any(totals[label] < targets[label] for label in LABELS):
        for label in LABELS:
            if totals[label] >= targets[label]:
                continue
            index = indices[label]
            if index > 2 * targets[label] // args.batch + 8:
                raise ValueError("Low acceptance")
            seed, prompts = prompt_batch(label, index, args.batch)
            tokens = [
                tok.encode(
                    tok.apply_chat_template(
                        [dict(role="user", content=p)],
                        tokenize=False,
                        add_generation_prompt=True,
                    ),
                    add_special_tokens=False,
                )
                for p in prompts
            ]
            common = 0
            for col in zip(*tokens):
                if len(set(col)) != 1:
                    break
                common += 1
            common = min(common, min(map(len, tokens)) - 2)
            cache = make_prompt_cache(model)
            model(mx.array([tokens[0][:common]]), cache=cache)
            mx.eval([c.state for c in cache])
            mx.random.seed(seed)
            t0 = time.monotonic()
            texts, emitted = generate(
                model, tok, [t[common:] for t in tokens], cache, args.width, args.limit
            )
            rows = []
            for p, t, ids in zip(prompts, texts, emitted):
                clean = t.strip().strip('«»"“”').strip()
                why = "limit" if len(ids) >= args.limit else screen.consider(clean)
                if not why:
                    totals[label] += 1
                rows.append(dict(prompt=p, raw=t, review=clean, rejection=why))
            elapsed = time.monotonic() - t0
            info = dict(
                model=MODEL,
                revision=REVISION,
                seed=seed,
                label=label,
                index=index,
                batch=args.batch,
                width=args.width,
                max_tokens=args.limit,
                temp=0.75,
                min_p=0.05,
                seconds=elapsed,
                peak_gb=mx.get_peak_memory() / 1e9,
                rows=rows,
            )
            out = dest / f"batch_{index:04d}_{label}.json"
            if out.exists():
                raise FileExistsError(out)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(info, ensure_ascii=False))
            tmp.replace(out)
            indices[label] += 1
            print(
                label,
                index,
                dict(totals),
                round(elapsed, 1),
                "s",
                round(time.monotonic() - start, 1),
                "total",
                round(info["peak_gb"], 2),
                "GB",
                Counter(r["rejection"] for r in rows),
                flush=True,
            )
            if args.pilot and label == LABELS[-1]:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=5400)
    parser.add_argument("--per-class", type=int, nargs=3, metavar=("NEG", "NEU", "POS"))
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--limit", type=int, default=72)
    parser.add_argument("--folder", default="generation")
    parser.add_argument("--pilot", action="store_true")
    produce(parser.parse_args())
