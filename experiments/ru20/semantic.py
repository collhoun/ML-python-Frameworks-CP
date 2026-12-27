"""Поиск близких по смыслу повторов среди синтетических отзывов"""

import hashlib
import json
import argparse
import os
import re
from collections import Counter
from .generate import ROOT, SOURCE

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
THRESHOLD = 0.94
FILES = {
    "model.onnx": "783fea82d71a58179b830a4dbd2d58447e640609e98eedf9ffa12622d375a672",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}


def language_reason(label, text):
    t = text.lower()
    if re.search(r"[a-z][а-яё]|[а-яё][a-z]", t):
        return "mixed_script"
    if re.search(
        r"когда начала холодно|б[её]дра упали|не слезы|фиксирует груди|как и утверждается|груди упали|не подошли посадка|внутри этикетки|производил[аи]? впечатлени[ея] отсутстви[ея]|после использования.{0,15}после использования",
        t,
    ):
        return "phrasing"
    if label == "neutral" and re.search(
        r"\b(не держит\w*|протекает|с браком|торчат нитки|порв\w+|жм[её]т|маломер\w+|дискомфорт\w*|разош[её]л\w*|не совпал\w*|жестковат\w*|не соответству\w+|не приш\w+|в восторге|качественн\w*|удачн\w+)\b",
        t,
    ):
        return "neutral_opinion"
    if re.search(
        r"\b(закупалась|приобрелся|прислал[аи]сь|не доставляет|бракова[лн]а|бракованность|разочаровалась покупк\w*|как стен[ауы]|как бетон|в ночном|по талине|не соответствует описани[ея]|костюмация|вкусовые|придерживайся|вещь понравилась поделись|указанн\w+ факт|без метафор|продавалец|не подошл[аио] мне размер)\b",
        t,
    ):
        return "phrasing"
    if label == "neutral" and re.search(
        r"\b(очень|прекрасн\w*|выгодн\w*|отличн\w*|хорош\w*|идеальн\w*|порадова\w*|понрав\w*|довольн\w*|нравит\w*|рекомендую|удобн\w*|красив\w*|круто\w*|классн\w*|прелесть|зря|обидн\w*|ужас\w*|кошмар\w*|плох\w*|разочар\w*|испорчен\w*|неприят\w*|жаль|слишком|супер|спасибо|не подош\w*|не советую|к сожалению|брак\w*|неудоб\w*)\b",
        t,
    ):
        return "neutral_opinion"
    if label == "positive" and re.search(
        r"\b(не подош\w*|не советую|не понрав\w*|разочаров\w+|не рекомендую|не довольн\w*)\b",
        t,
    ):
        return "polar_conflict"
    return ""


def encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    ort.disable_telemetry_events()
    path = ROOT / "encoder"
    for name, s in FILES.items():
        with (path / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == s
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    ses = ort.InferenceSession(
        str(path / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    t = Tokenizer.from_file(str(path / "tokenizer.json"))
    t.enable_padding(pad_id=1, pad_token="<pad>")
    t.enable_truncation(max_length=128)
    return ses, t


def embed(ses, t, texts):
    import numpy as np

    order = np.argsort([len(x) for x in texts], kind="stable")
    result = np.zeros((len(texts), 384), dtype=np.float32)
    for i in range(0, len(order), 32):
        ix = order[i : i + 32]
        batch = t.encode_batch([texts[j] for j in ix])
        tokens = np.array([x.ids for x in batch], dtype=np.int64)
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        vec = ses.run(
            None,
            {
                "input_ids": tokens,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(tokens),
            },
        )[0]
        pooled = (vec * mask[:, :, None].astype(np.float32)).sum(axis=1)
        result[ix] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return result


def decisions(texts, labels, matrix, n):
    # Первые 5 000 преобразованных отзывов оставляем как есть, их исходники в сравнении не участвуют
    import numpy as np

    reasons = [""] * len(labels)
    keep = np.ones(len(labels), dtype=bool)
    for i in range(n, len(labels), 256):
        block = matrix[i : i + 256] @ matrix[: i + 256].T
        for j, sim in enumerate(block, i):
            reason = language_reason(labels[j], texts[j])
            if not reason and np.any((sim[:j] >= THRESHOLD) & keep[:j]):
                reason = "paraphrase"
            if reason:
                keep[j] = False
                reasons[j] = reason
    return reasons


def run():
    import numpy as np

    temp = ROOT / "embeddings"
    temp.mkdir(exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = None
    labels, texts, ids, vectors = [], [], [], []
    files = [
        ROOT / "transformations.jsonl",
        *sorted((ROOT / "generation").glob("batch*.json")),
    ]
    for path in files:
        payload = path.read_bytes()
        if path.suffix == ".jsonl":
            rows = [
                (x["synthetic_id"], x["sentiment"], x["review"])
                for x in map(json.loads, payload.splitlines())
            ]
            n = len(rows)
        else:
            batch = json.loads(payload)
            rows = [
                (f"qwen:{batch['seed']}:{j}", batch["label"], x["review"])
                for j, x in enumerate(batch["rows"])
                if not x["rejection"]
            ]
        cache = temp / (hashlib.sha256(payload).hexdigest() + ".npy")
        if not cache.exists():
            if model is None:
                model = encoder()
            np.save(cache, embed(*model, [r[2] for r in rows]))
        vectors.append(np.load(cache, allow_pickle=False))
        for key, label, t in rows:
            ids.append(key)
            labels.append(label)
            texts.append(t)
    assert n == 5000 and len(set(ids)) == len(ids)
    why = decisions(texts, labels, np.concatenate(vectors), n)
    byid = dict(zip(ids[n:], why[n:]))
    print(
        Counter(byid.values()),
        Counter(label for label, r in zip(labels[n:], why[n:]) if not r),
    )
    info = dict(
        model=MODEL, revision=REVISION, cosine=THRESHOLD, files=FILES, reasons=byid
    )
    (ROOT / "semantic.json").write_text(json.dumps(info, indent=2))
    return ids, texts, np.concatenate(vectors)


def validate(data):
    import numpy as np

    ids, texts, vec = run()
    lookup = {i: k for k, i in enumerate(ids)}
    idx = [lookup[x["synthetic_id"]] for x in data]
    assert [texts[i] for i in idx] == [x["review"] for x in data]
    v = vec[idx]
    best = np.empty(len(data))
    pairs = 0
    sim_rows = []
    for i in range(0, len(v), 256):
        sims = v[i : i + 256] @ v.T
        for j, row in enumerate(sims, i):
            row[j] = -1
            k = int(np.argmax(row))
            best[j] = row[k]
            sim_rows.append((float(row[k]), j, k))
            for k in np.where(row[:j] >= THRESHOLD)[0]:
                assert "qwen" not in (data[k]["method"], data[j]["method"])
                pairs += 1
    assert best.max() < 1.0001
    top = [
        dict(
            cosine=round(s, 5),
            left=data[j]["synthetic_id"],
            right=data[k]["synthetic_id"],
        )
        for s, j, k in sorted(sim_rows, reverse=True)
        if j < k
    ][:20]
    info = dict(
        threshold=THRESHOLD,
        close_pairs_among_transforms=pairs,
        nearest_median=float(np.median(best)),
        nearest_p95=float(np.quantile(best, 0.95)),
        top=top,
    )
    (ROOT / "similarity.json").write_text(json.dumps(info, indent=2))
    import csv
    import random
    import re

    rng = random.Random(42)
    with (SOURCE / "split.csv").open() as f:
        reviews = [r["review"] for r in csv.DictReader(f) if int(r["fold"]) >= 0]
    manual = [
        r["review"]
        for r in map(
            json.loads, (SOURCE / "ozon_annotated.jsonl").read_text().splitlines()
        )
        if int(re.search(r"\d+$", r["source_id"])[0]) not in {70, 127, 130, 142}
    ]
    assert len(manual) == 150
    fresh = rng.sample(reviews, 90) + rng.sample(manual, 90)
    vectors = [embed(*encoder(), fresh)]
    names = ["ru", "ozon", "qwen", "synonym", "back_translation"]
    for name in names[2:]:
        vectors.append(
            v[rng.sample([i for i, r in enumerate(data) if r["method"] == name], 90)]
        )
    np.savez(
        ROOT / "projection.npz",
        groups=np.repeat(names, 90),
        vectors=np.concatenate(vectors),
    )
    print({k: v for k, v in info.items() if k != "top"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        validate(
            list(
                map(json.loads, (ROOT / "synthetic_20k.jsonl").read_text().splitlines())
            )
        )
    else:
        run()
