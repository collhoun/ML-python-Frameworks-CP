"""Способы получения синтетических отзывов для пилотных опытов"""

from functools import lru_cache
from pathlib import Path
import random
import re

METHODS = ("synonym", "back_translation", "insertion", "deletion", "replacement", "llm")
WORD = re.compile(r"[а-яё]+", re.IGNORECASE)
PROTECTED = re.compile(
    r"^(?:не|ни|нет|без|но|однако|зато|хотя|очень|слишком|совсем|почти|"
    r"отличн\w*|хорош\w*|плох\w*|ужас\w*|рекоменд\w*|доволь\w*|"
    r"разочар\w*|нрав\w*|понрав\w*|брак\w*|качеств\w*)$", re.IGNORECASE,
)
OPTIONAL = re.compile(
    r"(?:(?<=^)|(?<=[.!?]\s)|(?<=,\s))(?:кстати|например|собственно),[ \t]+|"
    r"\bя[ \t]+(?=(?:не[ \t]+)?(?:купил[а]?|покупал[а]?|заказал[а]?|заказывал[а]?|"
    r"получил[а]?|брал[а]?|взял[а]?|ношу|примерил[а]?|думал[а]?|ожидал[а]?|"
    r"решил[а]?|хотел[а]?|выбрал[а]?|доволен|довольна|рекомендую|советую)\b)|"
    r"\b(я|мне|уже|ещё|еще|просто)[ \t]+(?=\1\b)",
    re.IGNORECASE,
)
PRODUCTS = ("платье", "футболка", "блузка", "свитер", "джинсы", "брюки", "юбка",
            "куртка", "сумка", "ремень", "шапка", "бельё", "носки", "украшение")
TOPICS = {
    "посадка и размер": r"размер|сидит|посадк|маломер|велик",
    "качество пошива": r"шв[ыов]|нитк|пошив|строчк",
    "ткань и ощущения": r"ткан|материал|мягк|синтет",
    "цвет и внешний вид": r"цвет|фото|рисунок|выгляд",
    "доставка и упаковка": r"достав|упаков|посыл|пришл",
}
SENTIMENTS = {
    "negative": "отрицательная, автор недоволен покупкой",
    "neutral": "нейтральная, описание без явного одобрения или неодобрения",
    "positive": "положительная, автор доволен покупкой",
}
PERSPECTIVES = ("первое впечатление", "примерка", "сравнение с ожиданиями",
                "использование в обычный день", "осмотр покупки после доставки")
MODEL_IDS = {
    "back_translation": ("Helsinki-NLP/opus-mt-ru-en", "Helsinki-NLP/opus-mt-en-ru"),
    "insertion": ("cointegrated/rubert-tiny2",),
    "replacement": ("cointegrated/rubert-tiny2",),
    "llm": ("Qwen/Qwen3-4B-Instruct-2507",),
}


def replace_span(text, span, replacement):
    start, end = span
    if text[start:start + 1].isupper():
        replacement = replacement.capitalize()
    return text[:start] + replacement + text[end:]


def delete_word(text, rng):
    matches = list(OPTIONAL.finditer(text))
    if not matches:
        return ""
    match = rng.choice(matches)
    tail = text[match.end():]
    if text[match.start()].isupper():
        tail = tail[:1].upper() + tail[1:]
    return text[:match.start()] + tail


class Generator:
    def __init__(self, method, device, wordnet_path=None):
        self.method = method
        self.wordnet = None
        self.wordnet_path = None
        self.model_versions = {}
        if method in {"synonym", "replacement", "llm"}:
            import pymorphy3

            self.morph = pymorphy3.MorphAnalyzer()
        if method in {"synonym", "replacement"}:
            import ruwordnet

            self.wordnet = (ruwordnet.RuWordNet(filename_or_session=str(wordnet_path))
                            if wordnet_path else ruwordnet.RuWordNet())
            self.wordnet_path = Path(self.wordnet.session.get_bind().url.database)
        if method in MODEL_IDS:
            import torch
            from transformers import pipeline

            self.device = 0 if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else -1
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Select a GPU runtime or use --device cpu.")
            task = {"back_translation": "translation", "llm": "text-generation"}.get(method, "fill-mask")
            self.pipelines = []
            for model_id in MODEL_IDS[method]:
                options = {"torch_dtype": torch.float16} if method == "llm" and self.device == 0 else {}
                model = pipeline(task, model=model_id, device=self.device, **options)
                self.pipelines.append(model)
                self.model_versions[model_id] = model.model.config._commit_hash

    @lru_cache(maxsize=8192)
    def synonyms(self, lemma):
        return {
            member.lemma.lower()
            for sense in self.wordnet.get_senses(lemma.upper())
            if sense.synset
            for member in sense.synset.senses
            if member.lemma and WORD.fullmatch(member.lemma) and member.lemma.lower() != lemma
        }

    def eligible_words(self, text):
        for match in WORD.finditer(text):
            word = match.group()
            if len(word) < 4 or PROTECTED.fullmatch(word) or word.isupper():
                continue
            parsed = self.morph.parse(word)[0]
            if parsed.tag.POS == "NOUN" and "Name" not in parsed.tag and "Surn" not in parsed.tag:
                yield match, parsed

    def generate(self, reviews, labels, seeds):
        rngs = [random.Random(seed) for seed in seeds]
        if self.method == "deletion":
            return [delete_word(text, rng) for text, rng in zip(reviews, rngs, strict=True)]
        if self.method == "synonym":
            return [self.swap_synonym(text, rng) for text, rng in zip(reviews, rngs, strict=True)]
        if self.method in {"insertion", "replacement"}:
            return self.mask_words(reviews, rngs)
        if self.method == "back_translation":
            translated = reviews
            for translator in self.pipelines:
                output = translator(translated, batch_size=len(reviews), truncation=True,
                                    max_new_tokens=384)
                translated = [row["translation_text"] for row in output]
            return translated
        prompts = [self.prompt(text, label, rng) for text, label, rng in zip(reviews, labels, rngs, strict=True)]
        model = self.pipelines[0]
        model.tokenizer.padding_side = "left"
        results = model(prompts, batch_size=len(reviews), do_sample=False,
                        max_new_tokens=160, return_full_text=False,
                        pad_token_id=model.tokenizer.eos_token_id)
        return [row[0]["generated_text"].strip().strip('«»"') for row in results]

    def swap_synonym(self, text, rng):
        words = list(self.eligible_words(text))
        rng.shuffle(words)
        for match, parsed in words:
            synonyms = sorted(self.synonyms(parsed.normal_form))
            rng.shuffle(synonyms)
            for synonym in synonyms:
                if PROTECTED.fullmatch(synonym):
                    continue
                for candidate in self.morph.parse(synonym):
                    if candidate.tag.POS != parsed.tag.POS or candidate.tag.gender != parsed.tag.gender:
                        continue
                    form = candidate.inflect({parsed.tag.case, parsed.tag.number} - {None})
                    if form and form.word != match.group().lower():
                        return replace_span(text, match.span(), form.word)
        return ""

    def mask_words(self, texts, rngs):
        model = self.pipelines[0]
        mask = model.tokenizer.mask_token
        requests = []
        positions = []
        for index, (text, rng) in enumerate(zip(texts, rngs, strict=True)):
            if self.method == "replacement":
                choices = list(self.eligible_words(text))
                if not choices:
                    continue
                match, parsed = rng.choice(choices)
                start, end = match.span()
                masked = text[:start] + mask + text[end:]
            else:
                gaps = list(re.finditer(r"(?<=[а-яё]) (?=[а-яё])", text, re.IGNORECASE))
                gaps = [gap for gap in gaps if not PROTECTED.fullmatch(
                    text[:gap.start()].split()[-1]
                ) and not PROTECTED.fullmatch(text[gap.end():].split()[0])]
                if not gaps:
                    continue
                start = end = rng.choice(gaps).end()
                parsed = None
                masked = text[:start] + mask + " " + text[end:]
            positions.append((index, start, end, parsed))
            requests.append(masked)

        outputs = [""] * len(texts)
        if not requests:
            return outputs
        results = model(requests, batch_size=len(requests), top_k=20)
        for (index, start, end, parsed), predictions in zip(positions, results, strict=True):
            original = texts[index]
            synonyms = self.synonyms(parsed.normal_form) | {parsed.normal_form} if parsed else set()
            for prediction in predictions:
                word = prediction["token_str"].strip()
                if not WORD.fullmatch(word) or len(word) < 3 or PROTECTED.fullmatch(word):
                    continue
                if parsed:
                    new = self.morph.parse(word)[0]
                    if new.normal_form in synonyms or (
                        new.tag.POS, new.tag.case, new.tag.number, new.tag.gender
                    ) != (parsed.tag.POS, parsed.tag.case, parsed.tag.number, parsed.tag.gender):
                        continue
                    outputs[index] = replace_span(original, (start, end), word)
                else:
                    outputs[index] = original[:start] + word + " " + original[end:]
                break
        return outputs

    def prompt(self, text, label, rng):
        lemmas = {self.morph.parse(word)[0].normal_form for word in WORD.findall(text.lower())}
        product = next((item for item in PRODUCTS if item in lemmas), "одежда или аксессуар")
        topics = [topic for topic, pattern in TOPICS.items() if re.search(pattern, text.lower())]
        topic = rng.choice(topics or list(TOPICS))
        length = min(70, max(6, len(WORD.findall(text))))
        return [{
            "role": "user",
            "content": (
                "Напиши один новый реалистичный отзыв покупателя интернет-магазина на русском языке. "
                f"Товар: {product}. Тема: {topic}. Ситуация: {rng.choice(PERSPECTIVES)}. "
                f"Тональность: {SENTIMENTS[label]}. Примерный объём: {length} слов. "
                "Верни только отзыв, без заголовка, комментариев и указания тональности."
            ),
        }]
