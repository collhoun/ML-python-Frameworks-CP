"""Replay the ten final text runs with an additional end-of-epoch training log loss."""

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from .final_reviews import LABELS, MIX, OUT, SEED, WORK, data, mix


def replay(train, features, labels, test, noisy, truth, saved, clean_predictions, noisy_predictions):
    # Same fixed six updates as rureviews_mix_experiment.fit, using averaged coefficients.
    model = SGDClassifier(loss="log_loss", alpha=1e-5, learning_rate="constant", eta0=0.1,
                          average=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    assert saved["fold"] == -1 and len(train) == saved["train_rows"]
    assert len(saved["curve"]) == mix.EPOCHS and len(truth) == saved["validation_rows"]
    curve = []
    for epoch, previous in enumerate(saved["curve"], 1):
        order = rng.permutation(train)
        model.partial_fit(features[order], labels[order], classes=LABELS)
        # Both values measure multiclass log loss after the epoch, without an L2 penalty.
        train_loss = log_loss(labels[train], model.predict_proba(features[train]), labels=LABELS)
        test_loss = log_loss(truth, model.predict_proba(test), labels=LABELS)
        clean = model.predict(test)
        scores = mix.sentiment_scores(truth, clean)
        assert previous["epoch"] == epoch
        for key, value in dict(loss=test_loss, **scores).items():
            np.testing.assert_allclose(value, previous[key], rtol=0, atol=1e-7, err_msg=f"{epoch=} {key}")
        curve.append(dict(epoch=epoch, train_loss=train_loss, test_loss=test_loss))
    damaged = model.predict(noisy)
    np.testing.assert_array_equal(clean, clean_predictions)
    np.testing.assert_array_equal(damaged, noisy_predictions)
    scores["noisy_macro_f1"] = mix.sentiment_scores(truth, damaged)["macro_f1"]
    for key, value in scores.items():
        np.testing.assert_allclose(value, saved[key], rtol=0, atol=1e-12)
    return dict(train_rows=len(train), curve=curve)


def run():
    main, extra = [json.loads((OUT / name).read_text(encoding="utf-8"))
                   for name in ("reviews.json", "extra_reviews.json")]
    real, manual, _, provenance = mix.load_inputs(WORK, MIX)
    assert main["provenance"] == provenance
    assert data.file_hash(WORK / "full.jsonl") == main["full_sha256"] == extra["full_sha256"]
    split = WORK / "split_-1.json"
    assert data.file_hash(split) == extra["splits"]["-1"]
    ids = json.loads(split.read_text(encoding="utf-8"))
    base = data.training_rows(real, None)
    valid = real.loc[real.fold == -1]
    assert list(base.source_id) == ids["pool"] and list(manual.source_id) == ids["manual"]
    assert list(valid.source_id) == ids["valid"] and set(ids["pool"]).isdisjoint(ids["valid"])

    # Hashing has no learned vocabulary. Share the same features across all ten variants.
    parts = [base, manual, *(pd.read_json(WORK / name, lines=True) for name in ("small.jsonl", "full.jsonl"))]
    frame = pd.concat([p[["review", "sentiment"]] for p in parts], ignore_index=True)
    assert set(frame.review.map(data.normalize)).isdisjoint(valid.normalized)
    full, hand, little, big = np.split(np.arange(len(frame)), np.cumsum([len(p) for p in parts[:-1]]))
    short = pd.Index(base.source_id).get_indexer(ids["small"])
    assert len(short) == 300 and short.min() >= 0
    runs = {"small_all_joint": [short, hand, big], "small_all_syn": [short, big]}
    for prefix, pool, synthetic in (("small", short, little), ("full", full, big)):
        for suffix, added in (("base", []), ("manual", [hand]), ("synthetic", [synthetic]),
                              ("joint", [hand, synthetic])):
            runs[f"{prefix}_{suffix}"] = [pool, *added]

    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32)
    features = vectorizer.transform(frame.review)
    test = vectorizer.transform(valid.review)
    noisy = vectorizer.transform(mix.typo_validation(valid))
    result = dict(seed=SEED, epochs=mix.EPOCHS, test_rows=len(valid),
                  metric="Multiclass log loss of predict_proba after each epoch, without regularization",
                  test={})
    for report, path in ((main, "predictions.jsonl"), (extra, "extra_predictions.jsonl")):
        assert report["seed"] == SEED and report["epochs"] == mix.EPOCHS
        predictions = pd.read_json(WORK / path, lines=True)
        np.testing.assert_array_equal(predictions.source_id, valid.source_id)
        np.testing.assert_array_equal(predictions.sentiment, valid.sentiment)
        for name, saved in report["test"].items():
            result["test"][name] = replay(np.concatenate(runs.pop(name)), features,
                                          frame.sentiment.to_numpy(), test, noisy, valid.sentiment.to_numpy(),
                                          saved, predictions[name], predictions[name + "_noisy"])
            print(name, "verified", flush=True)
    assert not runs
    data.write_json(OUT / "text_loss.json", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity checks")
    with threadpool_limits(limits=1):
        run()
